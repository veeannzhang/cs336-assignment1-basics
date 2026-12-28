import time
import resource
import pickle
import argparse
from pathlib import Path
from cs336_basics.train_BPE import bpe_tokenizer_trainer

def parse_args():
    parser = argparse.ArgumentParser(description="Train a tokenizer")
    parser.add_argument("--input_path", type=str, help="Input text file path")
    parser.add_argument("--vocab_size", type=int, help="Vocabulary size")
    parser.add_argument("output_prefix", type=str, help="Output path prefix")
    return parser.parse_args()

def main(args):
    # Benchmark configuration
    input_path = args.input_path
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
    
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with open(f"{args.output_prefix}_vocab.pkl", "wb") as vocab_file:
        pickle.dump(vocab, vocab_file)

    with open(f"{args.output_prefix}_merges.pkl", "wb") as merges_file:
        pickle.dump(merges, merges_file)

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    print(f"Peak memory usage in GiB on macOS: {peak_memory_gib:.2f} GiB")

if __name__ == "__main__":
    args = parse_args()
    main(args)