import time
import resource
import pickle
import psutil

from cs336_basics.train_BPE import bpe_tokenizer_trainer

def main():
    # Benchmark configuration
    input_path = "data/owt_train.txt"
    vocab_size = 32000
    special_tokens = ["<|endoftext|>"]

    # Record start time
    start_time = time.perf_counter()

    # Execute the function being benchmarked
    vocab, merges = bpe_tokenizer_trainer(input_path, vocab_size, special_tokens)
    
    # Record end time and calculate elapsed time
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    # Measure peak memory usage
    peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_memory_gib = peak_memory / (1024 ** 3)
    
    with open("artifacts/owt_vocab.pkl", "wb") as vocab_file:
        pickle.dump(vocab, vocab_file)
    
    with open("artifacts/owt_merges.pkl", "wb") as merges_file:
        pickle.dump(merges, merges_file)

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    print(f"Peak memory usage in GiB on macOS: {peak_memory_gib:.2f} GiB")

if __name__ == "__main__":
    main()