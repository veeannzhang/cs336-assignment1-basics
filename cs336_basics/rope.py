import torch
import torch.nn as nn
from einops import einsum, rearrange

class RoPE(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor
    
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.compute_rotations()
        
    def compute_rotations(self):
        k = torch.arange(0, self.d_k, 2)/2
        frequency = 1/torch.pow(self.theta, 2*k/self.d_k)
        positions = torch.arange(self.max_seq_len)
        angles = einsum(positions, frequency, "position, pair -> position pair")
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        
    def forward(self, x:torch.Tensor, token_positions: torch.Tensor):
        x_odd = x[..., 1::2]
        x_even = x[..., ::2]
        selected_cos = self.cos[token_positions]
        selected_sin = self.sin[token_positions]
        x_even_rotated = torch.mul(x_even, selected_cos) - torch.mul(x_odd, selected_sin)
        x_odd_rotated = torch.mul(x_even, selected_sin) + torch.mul(x_odd, selected_cos)
        return rearrange([x_even_rotated, x_odd_rotated], 't ... d -> ... (d t)')