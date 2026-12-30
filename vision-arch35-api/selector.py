# SPDX-License-Identifier: Apache-2.0

"""Compare first-use and cached arch35 direct RMSNorm after JIT warmup."""

import json
import statistics
import time

import torch
import torch_npu
from sgl_kernel_npu.implementation.triton.multimodal import add_rmsnorm as kernel
from sgl_kernel_npu.operators.multimodal import add_rmsnorm
from sgl_kernel_npu.operators.multimodal.add_rmsnorm import prepare_add_rmsnorm

torch.manual_seed(1214)
rounds = 21
results = {}
width = 1024
weight = torch.randn(width, device="npu", dtype=torch.float32)
for rows in (1564, 8580, 512):
    x = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    branch = torch.randn_like(x)
    out = torch.empty_like(x), torch.empty_like(x)
    expected = torch.empty_like(x), torch.empty_like(x)
    add_rmsnorm(x, branch, weight, 1e-6, out=expected, impl="torch_native")

    def run():
        add_rmsnorm(x, branch, weight, 1e-6, out=out)

    for _ in range(5):
        run()
    fused = prepare_add_rmsnorm(x) is not None
    samples = {"fused": fused, "miss_us": [], "hit_us": []}
    for i in range(rounds):
        for miss in (i % 2 == 0, i % 2 == 1):
            if miss:
                kernel._select_grid_reduction.cache_clear()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            run()
            torch.npu.synchronize()
            elapsed_us = (time.perf_counter_ns() - start) / 1000
            samples["miss_us" if miss else "hit_us"].append(elapsed_us)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            assert kernel._select_grid_reduction.cache_info().currsize == 1
    results[rows] = samples
    print(
        rows,
        fused,
        statistics.median(samples["miss_us"]),
        statistics.median(samples["hit_us"]),
    )

with open("selector-run.json", "w") as f:
    json.dump(results, f, indent=2)
