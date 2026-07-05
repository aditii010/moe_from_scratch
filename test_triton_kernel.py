"""
GPU-only correctness check for kernels/triton_moe_kernel.py — run this on
your A100 node, NOT here (no GPU in this sandbox to verify against).

    python tests/test_triton_kernel.py

Builds a random grouped-matmul problem, runs it through plain PyTorch and
through the Triton kernel, and asserts they match.
"""
import torch

from kernels.triton_moe_kernel import grouped_matmul


def reference_grouped_matmul(x_sorted, weights_stacked, group_offsets, group_sizes):
    E = weights_stacked.shape[0]
    out = torch.zeros(x_sorted.shape[0], weights_stacked.shape[2],
                       device=x_sorted.device, dtype=torch.float32)
    for e in range(E):
        start, size = int(group_offsets[e]), int(group_sizes[e])
        if size == 0:
            continue
        out[start:start + size] = x_sorted[start:start + size].float() @ weights_stacked[e].float()
    return out


def main():
    assert torch.cuda.is_available(), "this test requires a CUDA GPU"
    device = "cuda"
    torch.manual_seed(0)

    num_experts, K, N = 8, 256, 512
    counts = torch.randint(10, 100, (num_experts,), device=device)
    offsets = torch.cumsum(counts, dim=0) - counts
    M = int(counts.sum().item())

    x_sorted = torch.randn(M, K, device=device, dtype=torch.float16)
    weights = torch.randn(num_experts, K, N, device=device, dtype=torch.float16)

    out_triton = grouped_matmul(x_sorted, weights, offsets.int(), counts.int())
    out_ref = reference_grouped_matmul(x_sorted, weights, offsets, counts)

    max_diff = (out_triton - out_ref).abs().max().item()
    print(f"max abs diff: {max_diff:.6f}")
    assert torch.allclose(out_triton, out_ref, atol=1e-1, rtol=1e-2), \
        "Triton grouped matmul does not match reference — check stride/mask math before using in training"
    print("PASSED — Triton kernel matches reference grouped matmul")


if __name__ == "__main__":
    main()
