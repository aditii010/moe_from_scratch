"""
STEP 8 — Benchmark: dense vs MoE.

Builds matched-architecture dense and MoE models (same n_layer/n_head/
n_embd) and reports:
  - total parameters
  - active parameters per token (the number that actually matters for
    compute cost — for the dense model these two are equal by construction)
  - measured tokens/sec for a forward+backward step

The point this is built to demonstrate: MoE buys you a much larger total
parameter count (more "knowledge capacity") for roughly the same per-token
compute as a much smaller dense model. Throughput will still be somewhat
lower than active-param-matched dense on CPU/a single small GPU because of
routing/indexing overhead — that gap is exactly why production systems
invest in fused grouped-GEMM kernels (see kernels/triton_moe_kernel.py).

Usage:
    python benchmark.py --data_dir data
"""
import argparse
import os
import pickle
import time

import torch

from config import GPTConfig
from model.gpt import GPT


def build(model_type, meta, args):
    config = GPTConfig(
        vocab_size=meta["vocab_size"], block_size=args.block_size,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
        use_moe=(model_type == "moe"), num_experts=args.num_experts, top_k=args.top_k,
    )
    return GPT(config).to(args.device)


def measure_throughput(model, args, n_warmup=3, n_iters=20):
    x = torch.randint(0, model.config.vocab_size, (args.batch_size, args.block_size), device=args.device)
    y = torch.randint(0, model.config.vocab_size, (args.batch_size, args.block_size), device=args.device)

    for _ in range(n_warmup):
        _, loss = model(x, y)
        loss.backward()
        model.zero_grad(set_to_none=True)

    if args.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iters):
        _, loss = model(x, y)
        loss.backward()
        model.zero_grad(set_to_none=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    tokens = args.batch_size * args.block_size * n_iters
    return tokens / dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    print(f"device={args.device}  n_layer={args.n_layer} n_embd={args.n_embd} "
          f"num_experts={args.num_experts} top_k={args.top_k}\n")
    header = f"{'model':<8} {'total_params':>14} {'active_params/tok':>20} {'tokens/sec':>14}"
    print(header)
    print("-" * len(header))

    for model_type in ["dense", "moe"]:
        model = build(model_type, meta, args)
        tps = measure_throughput(model, args)
        print(f"{model_type:<8} {model.num_params():>14,} {model.num_params(active_only=True):>20,} {tps:>14,.0f}")


if __name__ == "__main__":
    main()
