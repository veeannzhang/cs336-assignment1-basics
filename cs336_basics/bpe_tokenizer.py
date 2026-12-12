import pickle
import regex as re

def process_text(text, special_tokens, PAT, escaped_special_tokens):
    encoded_text = []
    if special_tokens:
        pattern = f"({escaped_special_tokens})"
        chunk = re.split(pattern, text)
    else:
        chunk = [text]
    for text_chunk in chunk:
        if (special_tokens and text_chunk not in special_tokens) or (not special_tokens):
            if isinstance(text_chunk, str):
                tokens = re.finditer(PAT, text_chunk)
                for token in tokens:
                    encoded_token = token.group().encode("utf-8")
                    encoded_text.append(encoded_token)
        else:
            encoded_text.append(text_chunk.encode("utf-8"))
    return encoded_text

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
            
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def encode(self, text):
        token_ids = []
         
        # Pre-tokenization
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        if self.special_tokens:
            escaped_special_tokens = [re.escape(token) for token in self.special_tokens][::-1]
            escaped_special_tokens = "|".join(escaped_special_tokens)
        else:
            escaped_special_tokens = ""

        results= process_text(text, self.special_tokens, PAT, escaped_special_tokens)
        reverse_vocab = {}
        for idx, pretoken in self.vocab.items():
            reverse_vocab[pretoken] = idx
        special_tokens = [x.encode("utf-8") for x in self.special_tokens] if self.special_tokens else []
        for pretoken in results:
            cur_pretoken = []
            for i in range(len(pretoken)):
                cur_pretoken.append(pretoken[i:i+1])
            prev_pretoken = ()
            if self.special_tokens and pretoken in special_tokens:
                token_ids.append(reverse_vocab[pretoken])
            else:
                while cur_pretoken != prev_pretoken:
                    top_pair = ()
                    top_pair_idx = float("inf")
                    for i in range(len(cur_pretoken)-1):
                        pair = (cur_pretoken[i], cur_pretoken[i+1])
                        rank = self.merge_ranks.get(pair)
                        if rank is not None and rank < top_pair_idx:
                            top_pair_idx = rank
                            top_pair = pair
                    if top_pair:
                        merged_pair = top_pair[0] + top_pair[1]
                        prev_pretoken = cur_pretoken
                    else:
                        break
                    j = 0
                    cur_pretoken_list = []
                    while j < len(prev_pretoken):
                        if j < len(prev_pretoken) - 1 and prev_pretoken[j] + prev_pretoken[j+1] == merged_pair:
                            cur_pretoken_list.append(merged_pair)
                            j += 1
                        else:
                            cur_pretoken_list.append(prev_pretoken[j])
                        j += 1
                    if cur_pretoken_list: 
                        cur_pretoken = cur_pretoken_list
                for x in cur_pretoken:
                    token_ids.append(reverse_vocab[x])
                        
        return token_ids
                                   
    def encode_iterable(self, iterable):
        for input in iterable:
            token_ids = self.encode(input)
            for token_id in token_ids:
                yield token_id
    
    def decode(self, ids):
        joined_bytes = b''
        for token_id in ids:
            joined_bytes += self.vocab[token_id]
        return joined_bytes.decode("utf-8", errors='replace')