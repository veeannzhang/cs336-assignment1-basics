import torch
import torch.nn as nn
from einops import einsum

class Embedding(nn.Module):
    def __init__(self, num_embedding, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embedding = num_embedding
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(self.num_embedding, self.embedding_dim, device=device, dtype=dtype)
        )
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=1,
            a=-3,
            b=3
        )
        
    def forward(self, token_ids):
        return self.weight[token_ids]
               