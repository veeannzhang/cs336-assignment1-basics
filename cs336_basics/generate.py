import torch
import numpy as np
from cs336_basics.attention import softmax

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
            if next_token.item() == endoftext_id:
                break
            
            token_ids.append(next_token.item())
            generated_ids.append(next_token.item())
            generated_tokens += 1
            
    return tokenizer.decode(generated_ids)
            