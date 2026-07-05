"""
STEP 9 — Routing visualization.

Loads a trained MoE checkpoint, runs one batch of (real or your own) text
through it, and plots, per MoE layer:
  - how many tokens each expert received as its top-1 choice
  - how many tokens were dropped for exceeding expert capacity

This is the plot you want in a report/slide: it's the direct visual
evidence that the load-balancing loss is doing its job (or isn't, if you
see one expert eating everything).

Usage:
    python visualize_routing.py --checkpoint checkpoints/moe_final.pt
    python visualize_routing.py --checkpoint checkpoints/moe_final.pt --sample_text "To be or not to be"
"""
import argparse
import os
import pickle

import numpy as np
import torch
import matplotlib.pyplot as plt

from model.gpt import GPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/moe_final.pt")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--sample_text", default=None)
    p.add_argument("--out_path", default="expert_routing.png")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = ckpt["config"]
    model = GPT(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    if args.sample_text:
        text = args.sample_text
        id_list = [stoi[c] for c in text if c in stoi]
        ids = torch.tensor([id_list], device=args.device)
    else:
        data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
        start = np.random.randint(0, max(1, len(data) - config.block_size))
        chunk = data[start:start + config.block_size].astype(np.int64)
        ids = torch.from_numpy(chunk).unsqueeze(0).to(args.device)
        text = "".join(itos[i] for i in chunk.tolist())

    with torch.no_grad():
        model(ids)

    moe_block_indices = [i for i, b in enumerate(model.blocks) if b.use_moe]
    n_moe = len(moe_block_indices)
    if n_moe == 0:
        print("This checkpoint has no MoE layers (it's a dense model) — nothing to visualize.")
        return

    fig, axes = plt.subplots(n_moe, 1, figsize=(10, 3 * n_moe), squeeze=False)
    for row, block_idx in enumerate(moe_block_indices):
        stats = model.blocks[block_idx].ffn.last_routing_stats
        top1 = stats["top_k_idx"][:, 0].cpu().numpy()
        counts = np.bincount(top1, minlength=config.num_experts)

        ax = axes[row, 0]
        ax.bar(range(config.num_experts), counts, color="steelblue")
        ax.set_title(
            f"Block {block_idx} — top-1 expert load "
            f"(dropped={stats.get('dropped_tokens', 0)}, capacity={stats.get('capacity', '?')})"
        )
        ax.set_xlabel("expert id")
        ax.set_ylabel("# tokens (top-1)")
        ax.set_xticks(range(config.num_experts))

    plt.tight_layout()
    plt.savefig(args.out_path, dpi=150)
    print(f"saved {args.out_path}")
    print(f"\nrouted sample text (first 200 chars):\n{text[:200]}")


if __name__ == "__main__":
    main()
