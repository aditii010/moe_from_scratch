"""
STEP 10 — Tests. Run with: pytest tests/ -v

These exist to make trusting `_dispatch_grouped` (the fast path actually
used in training) more than vibes:
  1. it must produce the same output as `_dispatch_naive` (the obviously-
     correct masked-loop reference)
  2. the load-balancing loss must actually be lower for uniform routing
     than for collapsed routing
  3. gradients must reach the router and the experts that received tokens
"""
import torch

from config import GPTConfig
from model.moe_layer import MoELayer


def make_config(**overrides):
    cfg = GPTConfig(vocab_size=10, n_embd=32, n_head=4, num_experts=4, top_k=2,
                     moe_ffn_mult=2.0, dropout=0.0, bias=False, capacity_factor=10.0)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_output_shape():
    cfg = make_config()
    layer = MoELayer(cfg)
    x = torch.randn(2, 5, cfg.n_embd)
    out, aux, z = layer(x)
    assert out.shape == x.shape
    assert aux.ndim == 0 and z.ndim == 0


def test_naive_vs_grouped_dispatch_match():
    torch.manual_seed(0)
    cfg = make_config()
    layer = MoELayer(cfg)
    x = torch.randn(3, 7, cfg.n_embd)
    x_flat = x.reshape(-1, cfg.n_embd)

    router_logits = layer.router(x_flat)
    probs = torch.softmax(router_logits, dim=-1)
    top_k_probs, top_k_idx = probs.topk(cfg.top_k, dim=-1)
    top_k_probs = top_k_probs / top_k_probs.sum(-1, keepdim=True)

    out_naive = layer._dispatch_naive(x_flat, top_k_idx, top_k_probs)
    out_grouped = layer._dispatch_grouped(x_flat, top_k_idx, top_k_probs)
    assert torch.allclose(out_naive, out_grouped, atol=1e-5), \
        "fast grouped dispatch diverged from the naive reference implementation"


def test_load_balancing_loss_minimized_when_uniform():
    cfg = make_config(num_experts=4)
    layer = MoELayer(cfg)
    N = 8

    uniform_idx = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0],
                                 [0, 1], [1, 2], [2, 3], [3, 0]])
    uniform_probs = torch.full((N, cfg.num_experts), 1.0 / cfg.num_experts)
    loss_uniform = layer._load_balancing_loss(uniform_probs, uniform_idx)

    skewed_idx = torch.zeros((N, 2), dtype=torch.long)   # everyone's top-1 is expert 0
    skewed_probs = torch.zeros((N, cfg.num_experts))
    skewed_probs[:, 0] = 1.0
    loss_skewed = layer._load_balancing_loss(skewed_probs, skewed_idx)

    assert loss_uniform < loss_skewed, "uniform routing should minimize the load-balancing loss"


def test_gradients_reach_router_and_experts():
    torch.manual_seed(1)
    cfg = make_config(num_experts=4, top_k=2)
    layer = MoELayer(cfg)
    x = torch.randn(4, 6, cfg.n_embd, requires_grad=True)

    out, aux, z = layer(x)
    (out.sum() + aux + z).backward()

    assert layer.router.weight.grad is not None
    n_experts_with_grad = sum(
        1 for e in layer.experts if any(p.grad is not None and p.grad.abs().sum() > 0 for p in e.parameters())
    )
    assert n_experts_with_grad > 0, "no expert received gradient — routing is broken"


def test_capacity_drop_actually_drops():
    """With a tiny capacity_factor, overflow tokens must be dropped (not crash)."""
    cfg = make_config(num_experts=4, top_k=1, capacity_factor=0.1)
    layer = MoELayer(cfg)
    x = torch.randn(8, 16, cfg.n_embd)   # 128 tokens, top_k=1 -> capacity ~3 per expert
    out, aux, z = layer(x)
    assert out.shape == x.shape
    assert layer.last_routing_stats["dropped_tokens"] > 0, \
        "expected some tokens to be dropped at this tiny capacity_factor"
