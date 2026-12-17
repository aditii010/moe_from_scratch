"""
STEP 4 — The Mixture-of-Experts layer. This is the centerpiece of the project.

Pipeline per forward pass:
  1. A linear router produces logits over `num_experts` for every token.
  2. (Training only, if router_noise_std > 0) Gaussian noise is added to the
     logits — "Noisy Top-K Gating" (Shazeer et al., 2017) — to stop the
     router from collapsing onto a small subset of experts early on.
  3. Softmax over ALL experts, then keep only the top_k probabilities and
     renormalize them to sum to 1 (this is the Mixtral gating convention —
     Switch Transformer uses top_k=1 with no renormalization needed).
  4. Each token is dispatched to its top_k experts, each expert's SwiGLU is
     applied, and outputs are combined with the renormalized gate weights.
  5. Two auxiliary losses are computed and returned (already weighted) for
     the caller to add into the total training loss:
       - load-balancing loss   (Switch Transformer, Fedus et al. 2021, eq. 4)
       - router z-loss         (ST-MoE, Zoph et al. 2022 — stabilizes router
                                 logit magnitude so softmax doesn't saturate)

Two interchangeable dispatch implementations are provided on purpose:
  - `_dispatch_naive`   : masked loop over experts, computed on the full
                          token batch every time. O(num_experts) full passes.
                          Trivially correct, makes the routing math obvious,
                          deliberately not used in the hot path.
  - `_dispatch_grouped` : sorts tokens by assigned expert and runs each
                          expert ONLY on the tokens actually routed to it —
                          this is the approach real implementations use
                          (Switch Transformer / Mixtral / DeepSpeed-MoE).
                          This is what `forward()` actually calls.
`tests/test_moe_layer.py` checks the two produce numerically identical
output, so the fast path can be trusted without re-deriving it by hand.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffn import SwiGLU


class MoELayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_embd = config.n_embd
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.capacity_factor = config.capacity_factor
        self.router_noise_std = config.router_noise_std
        self.aux_loss_weight = config.aux_loss_weight
        self.router_z_loss_weight = config.router_z_loss_weight

        self.router = nn.Linear(config.n_embd, config.num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(config.n_embd, config.moe_ffn_mult, config.bias, config.dropout)
            for _ in range(config.num_experts)
        ])

        # populated on every forward() call; read by visualize_routing.py
        self.last_routing_stats = {}

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)                                  # (N, C), N = B*T

        router_logits = self.router(x_flat)                        # (N, E)
        if self.training and self.router_noise_std > 0:
            router_logits = router_logits + torch.randn_like(router_logits) * self.router_noise_std

        router_probs = F.softmax(router_logits, dim=-1)            # (N, E)
        top_k_probs, top_k_idx = router_probs.topk(self.top_k, dim=-1)   # (N, k) each
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)  # renormalize over chosen k

        out_flat = self._dispatch_grouped(x_flat, top_k_idx, top_k_probs)

        aux_loss = self._load_balancing_loss(router_probs, top_k_idx)
        z_loss = self._router_z_loss(router_logits)

        self.last_routing_stats["router_probs"] = router_probs.detach()
        self.last_routing_stats["top_k_idx"] = top_k_idx.detach()

        return out_flat.reshape(B, T, C), self.aux_loss_weight * aux_loss, self.router_z_loss_weight * z_loss

    # ---------------- expert dispatch ----------------

    def _dispatch_grouped(self, x_flat, top_k_idx, top_k_probs):
        """Sort (token, chosen-expert) pairs by expert id, then run each
        expert once on its contiguous block. Tokens beyond an expert's
        capacity are dropped (Switch-Transformer style) — their output stays
        zero for that routing slot, which the model has to learn to tolerate,
        exactly like it would in production with bursty input distributions.
        """
        N, C = x_flat.shape
        k = self.top_k
        capacity = max(1, int(self.capacity_factor * N * k / self.num_experts))

        flat_expert_idx = top_k_idx.reshape(-1)                     # (N*k,)
        flat_gate = top_k_probs.reshape(-1)                         # (N*k,)
        flat_token_idx = torch.arange(N, device=x_flat.device).repeat_interleave(k)

        out_flat = torch.zeros_like(x_flat)

        sort_order = torch.argsort(flat_expert_idx)
        sorted_expert_idx = flat_expert_idx[sort_order]
        sorted_token_idx = flat_token_idx[sort_order]
        sorted_gate = flat_gate[sort_order]

        counts = torch.bincount(sorted_expert_idx, minlength=self.num_experts)
        offsets = torch.cumsum(counts, dim=0) - counts

        dropped = 0
        for e in range(self.num_experts):
            start = int(offsets[e].item())
            count = int(counts[e].item())
            if count == 0:
                continue
            if count > capacity:
                dropped += count - capacity
                count = capacity
            sl = slice(start, start + count)
            tok_idx = sorted_token_idx[sl]
            gate = sorted_gate[sl]
            expert_out = self.experts[e](x_flat[tok_idx])
            out_flat.index_add_(0, tok_idx, expert_out * gate.unsqueeze(-1))

        self.last_routing_stats["dropped_tokens"] = dropped
        self.last_routing_stats["capacity"] = capacity
        return out_flat

    def _dispatch_naive(self, x_flat, top_k_idx, top_k_probs):
        """Reference implementation used only by the unit test — no
        capacity limit, no dropping, just a direct masked loop so the
        routing math is unambiguous."""
        N, C = x_flat.shape
        out_flat = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            mask = (top_k_idx == e)                      # (N, k) bool
            if not mask.any():
                continue
            gate = (top_k_probs * mask).sum(dim=-1)       # (N,), 0 where not routed to e
            token_mask = gate > 0
            expert_out = self.experts[e](x_flat[token_mask])
            out_flat[token_mask] += expert_out * gate[token_mask].unsqueeze(-1)
        return out_flat

    # ---------------- auxiliary losses ----------------

    def _load_balancing_loss(self, router_probs, top_k_idx):
        """Switch Transformer load-balancing loss (Fedus et al. 2021, eq. 4):
        loss = E * sum_i f_i * P_i
        f_i = fraction of tokens whose TOP-1 choice is expert i
        P_i = average router probability mass expert i receives
        Minimized (-> E * (1/E) = 1, its floor) when routing is uniform;
        grows when a few experts dominate both selection and probability.
        """
        one_hot_top1 = F.one_hot(top_k_idx[:, 0], num_classes=self.num_experts).float()
        f = one_hot_top1.mean(dim=0)
        P = router_probs.mean(dim=0)
        return self.num_experts * torch.sum(f * P)

    def _router_z_loss(self, router_logits):
        """ST-MoE router z-loss (Zoph et al. 2022): penalizes large router
        logit magnitudes, which otherwise let softmax saturate and makes
        gradient-based load balancing sluggish."""
        log_z = torch.logsumexp(router_logits, dim=-1)
        return (log_z ** 2).mean()
