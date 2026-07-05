"""
STEP 1 — Rotary Positional Embeddings (RoPE).

Used by the attention block instead of learned/absolute positional
embeddings. This is the same positional scheme used in LLaMA / Mixtral /
GPT-NeoX, and it generalizes to sequence lengths longer than what was seen
in training better than learned embeddings do.

Reference: Su et al., "RoFormer: Enhanced Transformer with Rotary Position
Embedding", 2021.
"""
import torch


def precompute_rope_freqs(dim: int, seq_len: int, theta: float = 10000.0, device=None):
    """
    dim: head_dim (must be even — RoPE rotates pairs of dimensions)
    Returns cos, sin tables of shape (seq_len, dim/2).
    """
    assert dim % 2 == 0, "RoPE requires an even head dimension"
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, freqs)        # (seq_len, dim/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x:        (B, n_head, T, head_dim)
    cos, sin: (>=T, head_dim/2)  — sliced internally to the first T positions
    """
    B, H, T, D = x.shape
    x1, x2 = x[..., 0::2], x[..., 1::2]               # even / odd dims, each (B,H,T,D/2)
    cos_t = cos[:T].view(1, 1, T, D // 2)
    sin_t = sin[:T].view(1, 1, T, D // 2)
    rx1 = x1 * cos_t - x2 * sin_t
    rx2 = x1 * sin_t + x2 * cos_t
    return torch.stack([rx1, rx2], dim=-1).reshape(B, H, T, D)
