import torch.nn as nn
import torch
import math
from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None): 
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        self.reset_parameters()
    
    def reset_parameters(self):
        std = math.sqrt(2/(self.in_features + self.out_features))
        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=std,
            a=-3*std,
            b=3*std
        )
        
    def forward(self, x):
        x = einsum(x, self.weight, "... in_features, out_features in_features -> ... out_features")
        return x