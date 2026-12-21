import torch

def cross_entropy(logit, target):
    max_val = logit.max(dim=-1, keepdim=True).values
    subtracted = logit - max_val
    exp_vals = subtracted.exp()
    log_sum = torch.log(exp_vals.sum(dim=-1))
    target_logits = torch.gather(subtracted, dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    log_total = log_sum - target_logits
    return torch.mean(log_total)