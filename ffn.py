"""
STEP 3 — Dense feed-forward block (SwiGLU).

This is the LLaMA/Mixtral-style gated FFN: silu(gate(x)) * up(x), then
projected back down. The reason this file matters for the MoE story: an
"expert" in step 5 is *exactly one of these*, unmodified. There is no
special "expert architecture" — sparsity comes entirely from how many of
these get instantiated and how tokens get routed between them.
"""
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int, hidden_mult: float, bias: bool, dropout: float):
        super().__init__()
        hidden_dim = int(hidden_mult * n_embd)
        self.gate_proj = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
