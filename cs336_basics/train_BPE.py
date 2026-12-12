from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
from multiprocessing import Pool
from line_profiler import profile
import heapq

class Pair:
        def __init__(self, pair, frequency):
                self.pair = pair
                self.frequency = frequency
        
        def __lt__(self, other): 
                if self.frequency > other.frequency:
                        return True
                elif self.frequency == other.frequency:
                        if self.pair[0] > other.pair[0]:
                                return True
                        elif self.pair[0] == other.pair[0]:
                                return self.pair[1] > other.pair[1]
                        else:
                                return False
                else:
                        return False

def worker_process_chunk(input_path, start, end, special_tokens, PAT, escaped_special_tokens):
        worker_frequency_count = {}
        with open(input_path, "rb") as file:
                file.seek(start)
                chunk = file.read(end - start)
                if special_tokens == []:
                        decoded_chunk = [chunk.decode("utf-8")]
                else:
                        decoded_chunk = re.split(escaped_special_tokens, chunk.decode("utf-8"))
                                        
                for text in decoded_chunk:
                        tokens = re.finditer(PAT, text)
                        for token in tokens:
                                encoded_token = token.group().encode("utf-8")
                                if encoded_token not in worker_frequency_count:
                                        worker_frequency_count[encoded_token] = 1
                                else:
                                        worker_frequency_count[encoded_token] += 1
        return worker_frequency_count

@profile                      
def bpe_tokenizer_trainer(
        input_path: str, # Path to a text file with BPE tokenizer training data
        vocab_size: int, # A positive integer that defines the maximum final vocabulary size (including the initial byte vocabulary, vocabulary items produced from merging, and any special tokens).
        special_tokens: list[str], # A list of strings to add to the vocabulary. 
): 
        """
        Trains a BPE tokenizer on the given input data.
        Output: 
        - vocab: dict[int, bytes]
        - merges list[tuple[bytes, bytes]]
        """
        vocab = {}
        
        # Vocabulary initialization: the first 256 tokens are the bytes, and then we add the special tokens.
        for i in range(256):
                vocab[i] = bytes([i])
        
        for j in range(len(special_tokens)):
                vocab[256 + j] = special_tokens[j].encode("utf-8")

        # Pre-tokenization
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        
        escaped_special_tokens = [re.escape(token) for token in special_tokens]
        escaped_special_tokens = "|".join(escaped_special_tokens)
        
        with open(input_path, "rb") as file:
                boundaries = find_chunk_boundaries(file, 128, b"<|endoftext|>")
                worker_input = []
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                        worker_input.append((input_path, start, end, special_tokens, PAT, escaped_special_tokens))
                        
        with Pool(processes=4) as pool:
                results = pool.starmap(worker_process_chunk, worker_input)
                        
        # Merge the frequency count tables from all worker processes
        frequency_count = {}
        for table in results:
                for key, value in table.items():
                        if key not in frequency_count:
                                frequency_count[key] = value
                        else:
                                frequency_count[key] += value
                                
        # BPE mergeing
        idx_to_pretoken = {}
        idx_to_frequency = {}
        for (id, (key, value)) in enumerate(frequency_count.items()):
                tuple_key = tuple(bytes([x]) for x in key)
                idx_to_pretoken[id] = tuple_key
                idx_to_frequency[id] = value
        
        # Count the frequency of each pair of tokens in the current vocabulary
        pair_frequency_count = {}
        pair_to_pretoken_idx = {}
        for idx, pretoken in idx_to_pretoken.items():
                for i in range(len(pretoken) - 1):
                        pair = (pretoken[i], pretoken[i + 1])
                        if pair not in pair_frequency_count:
                                pair_frequency_count[pair] = idx_to_frequency[idx]
                                pair_to_pretoken_idx[pair] = {idx}
                        else:
                                pair_frequency_count[pair] += idx_to_frequency[idx]
                                pair_to_pretoken_idx[pair].add(idx)

        merges = [] 
        
        pairs_heap = [Pair(key, value) for key, value in pair_frequency_count.items()]
        heapq.heapify(pairs_heap)
        
        while len(vocab) < vocab_size:
                if not pair_frequency_count:
                        return vocab, merges

                # Find the winning pair
                while pairs_heap:
                        popped_pair = heapq.heappop(pairs_heap)
                        if popped_pair.pair in pair_frequency_count and pair_frequency_count[popped_pair.pair] == popped_pair.frequency:
                                break
                else:
                        raise RuntimeError("No valid pairs left to merge.")
                
                merging_pair = popped_pair.pair 
                        
                # Add the winning pair to the merges list
                merges.append(merging_pair)
                # Update vocab with the new merged token
                vocab[len(vocab)] = merging_pair[0] + merging_pair[1]
                
                pretoken_idx_to_update = pair_to_pretoken_idx[merging_pair].copy()
                modified_pairs = set()
                
                for idx in pretoken_idx_to_update:
                        pretoken = idx_to_pretoken[idx]
                        frequency = idx_to_frequency[idx]
                        new_pretoken = []
                        i = 0
                        while i < len(pretoken):
                                if i < len(pretoken) - 1 and (pretoken[i], pretoken[i + 1]) == merging_pair:
                                        new_pretoken.append(pretoken[i] + pretoken[i + 1])
                                        
                                        # Skip the next token since it has been merged
                                        i += 1
                                else:
                                        new_pretoken.append(pretoken[i])
                                i += 1
                                
                        for i in range(len(pretoken) - 1):
                                pair = (pretoken[i], pretoken[i + 1])
                                pair_to_pretoken_idx[pair].discard(idx)
                                modified_pairs.add(pair)
                                pair_frequency_count[pair] -= frequency
                                if pair_frequency_count[pair] == 0:
                                        del pair_frequency_count[pair]
                                        del pair_to_pretoken_idx[pair]
                                
                        for i in range(len(new_pretoken) - 1):
                                pair = (new_pretoken[i], new_pretoken[i + 1])
                                modified_pairs.add(pair)
                                if pair not in pair_frequency_count:
                                        pair_frequency_count[pair] = frequency
                                        pair_to_pretoken_idx[pair] = {idx}
                                else:
                                        pair_frequency_count[pair] += frequency
                                        pair_to_pretoken_idx[pair].add(idx)
                                
                        idx_to_pretoken[idx] = tuple(new_pretoken)
                        
                for pair in modified_pairs:
                        if pair in pair_frequency_count:
                                heapq.heappush(pairs_heap, Pair(pair, pair_frequency_count[pair]))
                                
        return vocab, merges