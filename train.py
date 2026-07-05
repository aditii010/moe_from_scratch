"""
STEP 7 — Training loop.

Standard decoder-only LM training: AdamW, linear warmup + cosine decay,
gradient clipping, periodic train/val loss + perplexity logging, checkpoint
saved at the end. `--model dense` and `--model moe` run the exact same loop
over the exact same data — only the architecture changes — so any
difference you see in the logs is attributable to the MoE layer, not to
some other confound.

Usage:
    python train.py --model moe   --max_steps 3000
    python train.py --model dense --max_steps 3000
"""
import argparse
import os
import time
import math
import pickle

import numpy as np
import torch

from config import GPTConfig
from model.gpt import GPT


def get_batch(split, data_dir, block_size, batch_size, device):
    data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, data_dir, block_size, batch_size, device, eval_iters=50):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(split, data_dir, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["dense", "moe"], default="moe")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--capacity_factor", type=float, default=1.25)
    p.add_argument("--router_noise_std", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--max_lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        use_moe=(args.model == "moe"),
        num_experts=args.num_experts,
        top_k=args.top_k,
        capacity_factor=args.capacity_factor,
        router_noise_std=args.router_noise_std,
    )
    model = GPT(config).to(args.device)
    print(f"model={args.model}  total_params={model.num_params():,}  "
          f"active_params/token={model.num_params(active_only=True):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    for step in range(args.max_steps + 1):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch("train", args.data_dir, args.block_size, args.batch_size, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % args.eval_interval == 0:
            losses = estimate_loss(model, args.data_dir, args.block_size, args.batch_size,
                                    args.device, args.eval_iters)
            dt = time.time() - t0
            print(f"step {step:5d} | train_loss {losses['train']:.4f} | val_loss {losses['val']:.4f} | "
                  f"val_ppl {math.exp(losses['val']):.2f} | lr {lr:.2e} | {dt:.1f}s")

    ckpt_path = os.path.join(args.out_dir, f"{args.model}_final.pt")
    torch.save({"model": model.state_dict(), "config": config}, ckpt_path)
    print(f"saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
