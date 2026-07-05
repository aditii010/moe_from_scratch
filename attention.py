"""
STEP 2 — Causal self-attention.

Standard multi-head causal attention with RoPE. Uses
torch.nn.functional.scaled_dot_product_attention, which dispatches to a
fused Flash-Attention kernel on CUDA when available — the same algorithm
you implemented by hand in raw CUDA, just invoked through PyTorch's
built-in dispatcher here instead of a hand-written kernel.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import precompute_rope_freqs, apply_rope


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

        cos, sin = precompute_rope_freqs(self.head_dim, config.block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(C, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        cos = self.rope_cos.to(device=x.device, dtype=q.dtype)
        sin = self.rope_sin.to(device=x.device, dtype=q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))
