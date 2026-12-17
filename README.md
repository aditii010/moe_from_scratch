# Mixture of experts from scratch

A Mixtral-style mixture-of-experts GPT written from first principles in PyTorch: top-2 routing, capacity-limited
grouped dispatch, the Switch Transformer load-balancing loss, the ST-MoE router z-loss, and a Triton grouped-GEMM
kernel that runs every expert's matmul in one launch. A dense model with the same backbone trains through the same
loop, so any difference in the logs comes from the MoE layer.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/card-moe-dark.svg"><img alt="Dense GPT 14.2M parameters; MoE 88.5M total and 24.8M active per token" src="assets/card-moe-light.svg" width="100%"></picture>

<p align="center"><img src="expert_routing.png" width="560" alt="Top-1 expert load per block, with dropped-token counts"></p>
<p align="center"><sub>Top-1 tokens per expert in each block of a trained model, with tokens dropped at capacity.</sub></p>

## What is inside

| Piece | File | Notes |
|---|---|---|
| Router and gating | `model/moe_layer.py` | Softmax over all experts, keep top-k, renormalize (Mixtral convention). Optional noisy top-k gating |
| Grouped dispatch | `model/moe_layer.py` | Sort (token, expert) pairs by expert and run each expert once on its contiguous block. Tokens beyond capacity are dropped, Switch-style |
| Reference dispatch | `model/moe_layer.py` | Masked loop over experts, used only to test the fast path |
| Auxiliary losses | `model/moe_layer.py` | Switch load-balancing loss (Fedus et al. 2021) and ST-MoE router z-loss (Zoph et al. 2022) |
| Experts | `model/ffn.py` | SwiGLU feed-forward blocks |
| Backbone | `model/attention.py`, `model/rope.py`, `model/block.py`, `model/gpt.py` | Causal attention with RoPE, RMSNorm, no bias terms |
| Fused kernel | `kernels/triton_moe_kernel.py` | Grouped GEMM: one Triton program per (expert, row tile), the pattern MegaBlocks and vLLM's fused MoE use |
| Training | `train.py` | AdamW, warmup plus cosine decay, gradient clipping, `--model moe` or `--model dense` |
| Benchmark | `benchmark.py` | Total parameters, active parameters per token and tokens per second, dense vs MoE |
| Routing plot | `visualize_routing.py` | Per-layer expert load and dropped tokens from a checkpoint |

## Capacity versus compute

With the default config (6 layers, 384-dim, 8 experts, top-2, character-level vocabulary):

| | Total parameters | Active per token |
|---|---:|---:|
| Dense | 14.2M | 14.2M |
| MoE | 88.5M | 24.8M |

The MoE model holds 6.2 times the parameters of the dense one while each token only touches 1.7 times as many.

## Run it

```bash
pip install -r requirements.txt
python data/prepare_data.py                 # tinyshakespeare, character level
python train.py --model moe   --max_steps 3000
python train.py --model dense --max_steps 3000
python benchmark.py --data_dir data
python visualize_routing.py --checkpoint checkpoints/moe_final.pt
python -m pytest tests/test_moe_layer.py    # CPU
```

The unit tests check that grouped dispatch matches the reference loop exactly, that the load-balancing loss is
lower for uniform routing than for collapsed routing, and that gradients reach the router and every expert that
received tokens.

## Status

The model, losses and unit tests pass on CPU. The Triton kernel has a correctness test against plain PyTorch
(`tests/test_triton_kernel.py`) that needs a CUDA GPU and has not been run yet, so the fused path is not wired into
training.


---

More of my GPU and LLM systems work: [github.com/aditii010](https://github.com/aditii010)
