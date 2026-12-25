import torch
import torch.nn as nn
from einops import einsum, rearrange
import math
from cs336_basics.layers import Linear
from cs336_basics.rope import RoPE

def softmax(input, dim_i):
    max_val = input.max(dim=dim_i, keepdim=True).values
    subtracted = input - max_val 
    exp_vals = subtracted.exp()
    return exp_vals/exp_vals.sum(dim=dim_i, keepdim=True)

def scaled_dot_product_attention(q, k, v, mask):
    d_k = q.shape[-1]
    attention = einsum(k, q, "... m dk, ... n dk -> ... n m")
    scaled_attention = attention/math.sqrt(d_k)
    if mask is not None:
        masked_scaled_attention = scaled_attention.masked_fill(~mask, float("-inf"))
    else:
        masked_scaled_attention = scaled_attention
    return torch.matmul(softmax(masked_scaled_attention, dim_i=-1), v)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, theta=None, max_seq_len=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        if theta is not None and max_seq_len is not None:
            self.theta = theta
            self.max_seq_len = max_seq_len
            self.rope = RoPE(self.theta, self.d_model//self.num_heads, self.max_seq_len)
        self.w_q = Linear(self.d_model, self.d_model)
        self.w_k = Linear(self.d_model, self.d_model)
        self.w_v = Linear(self.d_model, self.d_model)
        self.w_o = Linear(self.d_model, self.d_model)
        
    def forward(self, x, token_positions=None):
        seq_len = x.shape[-2]
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), diagonal=0)
        
        x_q = self.w_q.forward(x)
        x_k = self.w_k.forward(x)
        x_v = self.w_v.forward(x)
        x_q_multi = rearrange(x_q, "batch seq_len (h dim) -> batch h seq_len dim", h=self.num_heads)
        x_k_multi = rearrange(x_k, "batch seq_len (h dim) -> batch h seq_len dim", h=self.num_heads)
        x_v_multi = rearrange(x_v, "batch seq_len (h dim) -> batch h seq_len dim", h=self.num_heads)
        
        if token_positions is not None:
            multihead = scaled_dot_product_attention(self.rope(x_q_multi, token_positions), 
                                         self.rope(x_k_multi, token_positions), 
                                         x_v_multi, 
                                         causal_mask)
            
        else: 
            multihead = scaled_dot_product_attention(x_q_multi, 
                                                     x_k_multi, 
                                                     x_v_multi, 
                                                     causal_mask)
        concatenated_heads = rearrange(multihead, "batch h seq_len dim -> batch seq_len (h dim)")
        return self.w_o.forward(concatenated_heads)