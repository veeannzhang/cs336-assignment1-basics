import torch
import argparse
import pickle
import numpy as np
from cs336_basics.attention import softmax
from cs336_basics.bpe_tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM

def parse_args():
    parser = argparse.ArgumentParser(description="Generate texts")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--vocab_path", type=str, default="artifacts/tinystories_vocab.pkl", help="Vocabulary path")
    parser.add_argument("--merges_path", type=str, default="artifacts/tinystories_merges.pkl", help="Merges path")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="User text prompt")
    parser.add_argument("--temperature", type=float, default=0.8, help="Softmax temperature")
    parser.add_argument("--p", type=float, default=0.9, help="Top p")
    parser.add_argument("--max_tokens", type=int, default=512, help="Maximum number of tokens generated")
    parser.add_argument("--device", type=str, default="mps", help="Environment")
    parser.add_argument("--seed", type=int, default=42, help="Random seed number")
    return parser.parse_args()

def decode(model, prompt, temperature, p, max_tokens, tokenizer):
    token_ids = tokenizer.encode(prompt)
    generated_ids = []
    generated_tokens = 0
    endoftext_id = tokenizer.encode("<|endoftext|>")[0]
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        while generated_tokens < max_tokens:
            input_ids = token_ids
            if len(token_ids) > model.context_length:
                input_ids = token_ids[-model.context_length:]
            input_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
            predictions = model(input_tensor)
            last_token_logit = predictions[:, -1, :]/temperature
            
            q = softmax(last_token_logit, dim_i=-1)
            
            sorted_probs, sorted_indices = torch.sort(q, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs >= p
            remove_mask[..., 1:] = remove_mask[..., :-1].clone()
            remove_mask[..., 0] = False
            sorted_probs[remove_mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            
            sampled_sorted_index = torch.multinomial(sorted_probs, num_samples=1)
            next_token = torch.gather(sorted_indices, dim=-1, index=sampled_sorted_index)
            next_token_id = next_token.item()
            if next_token_id == endoftext_id:
                break
            
            token_ids.append(next_token_id)
            generated_ids.append(next_token_id)
            generated_tokens += 1
            
    return tokenizer.decode(generated_ids)

if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    
    with open(args.vocab_path, "rb") as file:
        vocab = pickle.load(file)
        
    with open(args.merges_path, "rb") as file:
        merges = pickle.load(file)
    
    tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"])
    model = TransformerLM(d_model=512, num_heads=16, d_ff=1344, vocab_size=len(vocab), context_length=256, num_layers=4, theta=10000, norm_type="pre", ffn_type="swiglu")
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)
    generated_text = decode(model, args.prompt, args.temperature, args.p, args.max_tokens, tokenizer)
    print(generated_text)