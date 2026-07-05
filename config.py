"""
STEP 0 — Configuration.

Every hyperparameter the rest of the project needs, in one place. Read this
file first — it doubles as a map of every concept the project touches.
"""
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class GPTConfig:
    # ---- data / sequence ----
    vocab_size: int = 65
    block_size: int = 256          # max context length (sequence length)

    # ---- transformer backbone ----
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False             # LLaMA/Mixtral-style: no bias terms in Linear layers

    # ---- dense FFN (used in non-MoE layers, and in the "dense" baseline model) ----
    dense_ffn_mult: float = 4.0    # hidden_dim = dense_ffn_mult * n_embd

    # ---- Mixture-of-Experts ----
    use_moe: bool = True
    moe_layers: Optional[List[int]] = None   # which block indices use MoE; None = all blocks
    num_experts: int = 8
    top_k: int = 2                  # how many experts each token is routed to
    moe_ffn_mult: float = 4.0       # hidden_dim per expert = moe_ffn_mult * n_embd
    capacity_factor: float = 1.25   # expert capacity = capacity_factor * (N*top_k/num_experts)
    router_noise_std: float = 0.0   # >0 enables Noisy Top-K Gating (Shazeer et al. 2017) during training
    aux_loss_weight: float = 0.01   # weight on the Switch-Transformer load-balancing loss
    router_z_loss_weight: float = 0.001  # weight on the ST-MoE router z-loss
