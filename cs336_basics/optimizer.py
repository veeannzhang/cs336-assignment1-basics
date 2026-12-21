from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        return loss
    
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps, weight_decay):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue 
                state = self.state[p]
                if not state:
                    m = torch.zeros_like(p)
                    v = torch.zeros_like(p)
                    state["m"] = m
                    state["v"] = v
                    state["t"] = 1
                t = state["t"]
                grad = p.grad.data
                lr_t = lr * math.sqrt(1-betas[1]**t)/(1-betas[0]**t)
                state["t"] += 1
                p.data -= lr * weight_decay * p.data
                state["m"] = betas[0] * state["m"]+(1-betas[0]) * grad
                state["v"] = betas[1] * state["v"] + (1-betas[1]) * grad**2
                p.data -= lr_t * state["m"]/(torch.sqrt(state["v"]) + eps)
        return loss
    
def lr_cosine_scheduler(t, alpha_max, alpha_min, T_w, T_c):
    if t < T_w:
        alpha_t = t/T_w*alpha_max
    elif T_w <= t and t <= T_c: 
        alpha_t = alpha_min + 1/2*(1 + math.cos((t-T_w)/(T_c - T_w)*math.pi))*(alpha_max - alpha_min)
    elif t > T_c:
        alpha_t = alpha_min
    return alpha_t

def gradient_clipping(params, M):
    eps = 1e-6
    g = 0
    params = list(params)
    for p in params:
        if p.grad is None:
            continue 
        g += p.grad.detach().square().sum()
    if g == 0:
        return
    norm = torch.sqrt(g) 
    if norm >= M:
        for p in params:
            if p.grad is not None:
                p.grad *= M/(norm + eps)
        