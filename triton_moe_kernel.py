"""
STEP 11 (bonus, GPU required) — Fused grouped-GEMM Triton kernel.

WHY THIS EXISTS
----------------
`model/moe_layer.py`'s `_dispatch_grouped` already avoids the worst
inefficiency (computing every expert on every token) by sorting tokens by
assigned expert. But it still launches one nn.Linear (one cuBLAS GEMM) per
expert, sequentially, in a Python loop. With small per-expert batches that
underutilizes the GPU and serializes work that doesn't have to be
serialized.

This kernel fuses the `up_proj` matmul for ALL experts into a single Triton
launch: one program instance per (expert, row-tile) pair, using the same
sorted-by-expert token order `_dispatch_grouped` already computes
(group_offsets / group_sizes below correspond to `offsets` / `counts`
there). This is the standard "grouped GEMM" pattern used in production MoE
kernels (e.g. MegaBlocks, vLLM's fused MoE kernel).

HONEST STATUS: this sandbox has no GPU, so this file is syntax-checked only
— NOT execution-tested. Triton kernels are easy to get subtly wrong (stride
math, masking at tile boundaries). Before trusting this in a training run,
run `tests/test_triton_kernel.py` on your A100 node and confirm it matches
plain PyTorch grouped matmul.

Usage (after validating correctness on GPU):
    from kernels.triton_moe_kernel import grouped_matmul
    out = grouped_matmul(x_sorted, weights_stacked, group_offsets, group_sizes)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def grouped_matmul_kernel(
    x_ptr, w_ptr, out_ptr,
    group_offsets_ptr, group_sizes_ptr,
    K, N,
    stride_xm, stride_xk,
    stride_we, stride_wk, stride_wn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """One program instance = one (expert, row-tile) pair.
    x:   (M, K)             tokens pre-sorted into contiguous per-expert blocks
    w:   (num_experts,K,N)  stacked expert weight matrices
    out: (M, N)
    """
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)

    group_start = tl.load(group_offsets_ptr + pid_e)
    group_size = tl.load(group_sizes_ptr + pid_e)

    row_start = pid_m * BLOCK_M
    if row_start >= group_size:
        return

    rows = group_start + row_start + tl.arange(0, BLOCK_M)
    row_mask = (row_start + tl.arange(0, BLOCK_M)) < group_size
    cols = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_idx = k0 + tl.arange(0, BLOCK_K)
        k_mask = k_idx < K

        x_ptrs = x_ptr + rows[:, None] * stride_xm + k_idx[None, :] * stride_xk
        x_block = tl.load(x_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)

        w_ptrs = (w_ptr + pid_e * stride_we
                  + k_idx[:, None] * stride_wk + cols[None, :] * stride_wn)
        w_block = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)

        acc += tl.dot(x_block, w_block)

    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc, mask=row_mask[:, None])


def grouped_matmul(x_sorted: torch.Tensor, weights_stacked: torch.Tensor,
                    group_offsets: torch.Tensor, group_sizes: torch.Tensor,
                    BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32) -> torch.Tensor:
    """
    x_sorted:         (M, K) — tokens pre-sorted by expert assignment
                       (this is `x_flat[sorted_token_idx]` from
                       `_dispatch_grouped` in model/moe_layer.py)
    weights_stacked:  (num_experts, K, N) — e.g. torch.stack([e.gate_proj.weight.T for e in experts])
    group_offsets:    (num_experts,) int32 — `offsets` from `_dispatch_grouped`
    group_sizes:      (num_experts,) int32 — `counts` from `_dispatch_grouped`
    """
    M, K = x_sorted.shape
    E, _, N = weights_stacked.shape
    out = torch.empty((M, N), device=x_sorted.device, dtype=torch.float32)

    max_rows_per_expert = int(group_sizes.max().item())
    grid = (E, triton.cdiv(max_rows_per_expert, BLOCK_M))

    grouped_matmul_kernel[grid](
        x_sorted, weights_stacked, out,
        group_offsets, group_sizes,
        K, N,
        x_sorted.stride(0), x_sorted.stride(1),
        weights_stacked.stride(0), weights_stacked.stride(1), weights_stacked.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return out
