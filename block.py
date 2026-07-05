"""
STEP 5 — RMSNorm + the transformer Block.

A Block is: RMSNorm -> attention -> residual -> RMSNorm -> FFN -> residual.
The FFN is either the dense SwiGLU (Step 3) or the MoE layer (Step 4),
decided per-block by `use_moe`. This is exactly the switch that lets
`model/gpt.py` build a dense baseline and an MoE model from the same code
by only changing which layers get `use_moe=True`.
"""
import torch
import torch.nn as nn

from .attention import CausalSelfAttention
from .ffn import SwiGLU
from .moe_layer import MoELayer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight


class Block(nn.Module):
    def __init__(self, config, use_moe: bool):
        super().__init__()
        self.use_moe = use_moe
        self.ln1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = RMSNorm(config.n_embd)
        if use_moe:
            self.ffn = MoELayer(config)
        else:
            self.ffn = SwiGLU(config.n_embd, config.dense_ffn_mult, config.bias, config.dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        if self.use_moe:
            ffn_out, aux_loss, z_loss = self.ffn(self.ln2(x))
            return x + ffn_out, aux_loss, z_loss
        else:
            x = x + self.ffn(self.ln2(x))
            return x, x.new_zeros(()), x.new_zeros(())
