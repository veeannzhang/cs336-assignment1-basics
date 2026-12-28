import torch
import torch.nn as nn
import math
from cs336_basics.attention import MultiHeadSelfAttention
from cs336_basics.layers import SwiGLU, SiLU, RMSNorm, Embedding, Linear

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, theta=None, max_seq_len=None, norm_type="pre", ffn_type="swiglu"):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.norm_type = norm_type
        self.multihead = MultiHeadSelfAttention(self.d_model, self.num_heads, 
                                                self.theta, self.max_seq_len) #4*d_model*d_model params
        if self.norm_type != "none":
            self.rms_1 = RMSNorm(self.d_model) # d_model params
            self.rms_2 = RMSNorm(self.d_model) # d_model params
        self.ffn = SwiGLU(self.d_model, self.d_ff) if ffn_type == "swiglu" else SiLU(self.d_model, self.d_ff) # 3*d_model*d_ff params
    
    def forward(self, x, token_positions=None):
        if self.theta is not None and self.max_seq_len is not None:
            token_positions = torch.arange(x.shape[-2], device=x.device)
        if self.norm_type == "pre":
            pre_norm_1 = self.rms_1(x)
            multihead = self.multihead(pre_norm_1, token_positions)
            multihead_with_residual = multihead + x
        elif self.norm_type == "post":
            multihead = self.multihead(x, token_positions)
            multihead_with_residual = self.rms_1(multihead + x)
        elif self.norm_type == "none":
            multihead = self.multihead(x, token_positions)
            multihead_with_residual = multihead + x
        
        if self.norm_type == "pre":
            pre_norm_2 = self.rms_2(multihead_with_residual)
            return multihead_with_residual + self.ffn(pre_norm_2)
        elif self.norm_type == "post":
            ffn_with_residual = multihead_with_residual + self.ffn(multihead_with_residual)
            return self.rms_2(ffn_with_residual)
        elif self.norm_type == "none":
            return multihead_with_residual + self.ffn(multihead_with_residual)
        
class TransformerLM(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, vocab_size, context_length, num_layers, 
                 theta, norm_type="pre", ffn_type="swiglu", weight_tying=False, std=1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.theta = theta
        self.max_seq_len = context_length
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.norm_type = norm_type
        self.ffn_type = ffn_type
        self.weight_tying = weight_tying
        self.std = 1/math.sqrt(self.d_model) if self.weight_tying else std
        if self.norm_type == "pre":
            self.rms = RMSNorm(self.d_model) # d_model params
        self.tm_block = nn.ModuleList([
            TransformerBlock(self.d_model, self.num_heads, self.d_ff, self.theta, self.context_length, self.norm_type, self.ffn_type) for _ in range(num_layers)
        ]) # num_layers * (4 * d_model * d_model + d_model + d_model + 3 * d_model * d_ff) 
        self.embedding = Embedding(self.vocab_size, self.d_model, self.std) # vocab_size * d_model
        self.linear = Linear(self.d_model, self.vocab_size) # d_model * vocab_size 
        if self.weight_tying:
            self.linear.weight = self.embedding.weight
            
    def forward(self, x):
        x = self.embedding(x)
        for i in range(self.num_layers):
            x = self.tm_block[i](x)
        if self.norm_type == "pre":
            x = self.rms(x)
        return self.linear(x)
