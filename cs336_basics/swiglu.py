import torch 
import torch.nn as nn
from cs336_basics.linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff=None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff else round(8/3*d_model/64)*64
        self.w1 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, self.d_model, device=device, dtype=dtype)
        self.w3 = Linear(self.d_model, self.d_ff, device=device, dtype=dtype)
        
    def forward(self, x):
        w1_x = self.w1.forward(x)
        silu = torch.mul(w1_x, torch.sigmoid(w1_x))
        w3_x = self.w3.forward(x)
        return self.w2.forward(torch.mul(silu, w3_x))
