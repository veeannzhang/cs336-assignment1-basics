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
    

class Embedding(nn.Module):
    def __init__(self, num_embedding, embedding_dim, std=1.0, device=None, dtype=None):
        super().__init__()
        self.num_embedding = num_embedding
        self.embedding_dim = embedding_dim
        self.std = std
        self.weight = nn.Parameter(
            torch.empty(self.num_embedding, self.embedding_dim, device=device, dtype=dtype)
        )
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=self.std,
            a=-3*self.std,
            b=3*self.std
        )
        
    def forward(self, token_ids):
        return self.weight[token_ids]

       
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )
        
    def forward(self, x: torch.Tensor):
        in_type = x.dtype
        x = x.to(torch.float32)
        rms_x = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        result = x/rms_x*self.weight
        return result.to(in_type)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff else round(8/3*d_model/64)*64
        self.w1 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device=device, dtype=dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        
    def forward(self, x):
        w1_x = self.w1(x)
        silu = torch.mul(w1_x, torch.sigmoid(w1_x))
        w3_x = self.w3(x)
        return self.w2(torch.mul(silu, w3_x))

class SiLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device=device, dtype=dtype)
        
    def forward(self, x):
        w1_x = self.w1(x)
        silu = torch.mul(w1_x, torch.sigmoid(w1_x))
        return self.w2(silu)