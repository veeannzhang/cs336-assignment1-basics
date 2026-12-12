from cs336_basics.bpe_tokenizer import Tokenizer
import random
import time
import numpy as np
import cProfile
import pstats

def serialize_token_ids(data_path, output_path, tokenizer):
    token_ids = []
    buffer_size = 1000000
    with open(data_path, "r", encoding="utf-8") as file, open(output_path, "wb") as output_file:
        for token_id in tokenizer.encode_iterable(file):
            token_ids.append(token_id)
            if len(token_ids) == buffer_size:
                uint16_data = np.array(token_ids, dtype=np.uint16)
                uint16_data.tofile(output_file)
                token_ids.clear()
        if token_ids:
            uint16_data = np.array(token_ids, dtype=np.uint16)
            uint16_data.tofile(output_file)

if __name__=="__main__":
    special_tokens=["<|endoftext|>"]
    
    # Sample 10 documents from each text
    with open("data/TinyStoriesV2-GPT4-valid.txt", "r", encoding="utf-8") as file:
        tiny_file = file.read()
        tiny_documents = tiny_file.split("<|endoftext|>")
        sampled_tiny_documents = random.sample(tiny_documents, 10)
    
    with open("data/owt_valid.txt", "r", encoding="utf-8") as file:
        owt_file = file.read()
        owt_documents = owt_file.split("<|endoftext|>")
        sampled_owt_documents = random.sample(owt_documents, 10)
        
    # Initialize Tokenizers
    tiny_bpe_tokenizer = Tokenizer.from_files(
        vocab_filepath='artifacts/tinystories_vocab.pkl',
        merges_filepath='artifacts/tinystories_merges.pkl',
        special_tokens=special_tokens,
    )
        
    owt_bpe_tokenizer = Tokenizer.from_files(
        vocab_filepath='artifacts/owt_vocab.pkl',
        merges_filepath='artifacts/owt_merges.pkl',
        special_tokens=special_tokens,
    )
    '''
    # Calculate compression ratio
    tiny_total_ids = 0
    tiny_total_bytes = 0
    owt_total_ids = 0
    owt_total_bytes = 0
    
    for i in range(10):
        tiny_ids = tiny_bpe_tokenizer.encode(sampled_tiny_documents[i])
        tiny_total_ids += len(tiny_ids)
        tiny_total_bytes += len(sampled_tiny_documents[i].encode("utf-8"))

    # Record start time
    start_time = time.perf_counter()
    for i in range(10):
        owt_ids = owt_bpe_tokenizer.encode(sampled_owt_documents[i])
        owt_total_ids += len(owt_ids)
        owt_total_bytes += len(sampled_owt_documents[i].encode("utf-8"))
    
    # Record end time and calculate elapsed time
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    
    tiny_compression_ratio = tiny_total_bytes/tiny_total_ids
    owt_compression_ratio = owt_total_bytes/owt_total_ids
    
    print("TinyStories compression ratio is: " + str(tiny_compression_ratio))
    print("OpenWebText compression ratio is: " + str(owt_compression_ratio))
    
    # Tokenize OpenWebText sample with TinyStories tokenizer
    total_ids = 0
    for i in range(10):
        ids = tiny_bpe_tokenizer.encode(sampled_owt_documents[i])
        total_ids += len(ids)
    compression_ratio = owt_total_bytes/total_ids
    
    print("OpenWebText compression ratio with TinyStories tokenizer is: " + str(compression_ratio))
    
    throughput = owt_total_bytes/elapsed_time
    print("The throughput is: " + str(throughput))
     
    time_pile = 825000000000/throughput
    print("Estimated time to tokenize the Pile dataset is: " + str(time_pile))
    '''
    '''
    serialize_token_ids("data/TinyStoriesV2-GPT4-train.txt", 
                        "data/tiny_train_uint16.npy", 
                        tiny_bpe_tokenizer
                        )
    '''
    serialize_token_ids("data/owt_train.txt", 
                        "data/owt_train_uint16.npy", 
                        owt_bpe_tokenizer
                        )
    
    serialize_token_ids("data/TinyStoriesV2-GPT4-valid.txt", 
                            "data/tiny_valid_uint16.npy", 
                            tiny_bpe_tokenizer
                            )
    
    serialize_token_ids("data/owt_valid.txt", 
                            "data/owt_valid_uint16.npy", 
                            owt_bpe_tokenizer
                            )
    