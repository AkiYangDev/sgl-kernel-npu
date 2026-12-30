# SPDX-License-Identifier: Apache-2.0
"""Compare full-image, local and fused RMSNorm on one NPU. No model required."""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from sgl_kernel_npu.implementation.triton.multimodal.add_rmsnorm import (
    add_rmsnorm as experimental_fused,
)
from sgl_kernel_npu.operators.multimodal import (
    add_residual_square,
    rmsnorm_from_mean_square,
)

WIDTH = 1024
EPS = 1e-6


def mismatches(a, b):
    return int((a != b).sum().item())


def measure(rows, local_rows, seed):
    g = torch.Generator().manual_seed(seed)

    def sample(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32)

    x = sample(rows, WIDTH).bfloat16().npu()
    branch = sample(rows, WIDTH).bfloat16().npu()
    weight = sample(WIDTH).npu()
    residual = x + branch
    squares = residual.float().square()
    whole_mean = squares.mean(-1, keepdim=True)
    ref = (residual.float() * torch.rsqrt(whole_mean + EPS) * weight).bfloat16()
    local = slice(0, local_rows)
    local_mean = squares[local].mean(-1, keepdim=True)
    local_ref = (
        residual[local].float() * torch.rsqrt(local_mean + EPS) * weight
    ).bfloat16()

    # Direct backend call for diagnosis only. Do not change the registry.
    dst = torch.empty_like(x[local])
    fused = torch.empty_like(dst)
    experimental_fused(x[local], branch[local], weight, EPS, out=(dst, fused))
    torch.testing.assert_close(dst, residual[local], atol=0, rtol=0)

    # SGLang's split path uses only the local slice of the original image grid.
    full_buffer = torch.zeros_like(squares)
    add_residual_square(x[local], branch[local], out=(dst, full_buffer[local]))
    torch.testing.assert_close(dst, residual[local], atol=0, rtol=0)
    torch.testing.assert_close(full_buffer[local], squares[local], atol=0, rtol=0)
    means = torch.empty_like(whole_mean)
    torch.mean(full_buffer, dim=-1, keepdim=True, out=means)
    split = torch.empty_like(dst)
    rmsnorm_from_mean_square(dst, means[local], weight, EPS, out=split)
    return dict(
        rows=rows,
        local_rows=local_rows,
        seed=seed,
        elements=local_rows * WIDTH,
        local_vs_full_mean=mismatches(local_mean, whole_mean[local]),
        split_vs_full_mean=mismatches(means[local], whole_mean[local]),
        local_vs_full_bf16=mismatches(local_ref, ref[local]),
        fused_vs_local_bf16=mismatches(fused, local_ref),
        fused_vs_full_bf16=mismatches(fused, ref[local]),
        split_vs_full_bf16=mismatches(split, ref[local]),
    )


if __name__ == "__main__":
    results = []
    for rows, shard in [(1564, 388), (8580, 2148)]:
        for n in (rows, shard):
            for seed in range(1214, 1222):
                result = measure(rows, n, seed)
                print(result)
                results.append(result)
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
