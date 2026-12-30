# SPDX-License-Identifier: Apache-2.0

from sgl_kernel_npu.operators.multimodal import (
    add_rmsnorm,
    resample_rows_u8,
    transpose_vision_groups,
)
from sgl_kernel_npu.implementation.triton.multimodal.add_rmsnorm import grid_add_rmsnorm
import torch, torch_npu

torch.manual_seed(1214)
counts = [0, 0]
size = 0
for n in [
    1,
    7,
    63,
    64,
    65,
    99,
    197,
    393,
    407,
    512,
    932,
    1037,
    1142,
    1352,
    1639,
    1977,
    2108,
    4936,
    1564,
    8580,
    17160,
    388,
    2148,
    3185,
    5625,
    8192,
    8195,
    8588,
    8639,
    8641,
    8642,
    8643,
    128,
    9216,
    16384,
    16388,
]:
    x = torch.randn((n + 2, 1024), device="npu", dtype=torch.bfloat16)[1:-1]
    b = torch.randn_like(x)
    w = torch.randn(1024, dtype=torch.float32, device=x.device)
    counts[int(grid_add_rmsnorm(x.device, n, 1024) is not None)] += 1
    for eps in [1e-6, 1e-5]:
        ref = add_rmsnorm(
            x,
            b,
            w,
            eps,
            out=(torch.empty_like(x), torch.empty_like(x)),
            impl="torch_native",
        )
        result = add_rmsnorm(x, b, w, eps, out=(x, torch.empty_like(x)))
        torch.testing.assert_close(result, ref, atol=0, rtol=0)
        size += x.numel()
print(
    "direct RMSNorm grids split, fused", counts, "BF16 normalized values checked", size
)
for d in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    x = torch.randn(67, 3, d, dtype=torch.bfloat16, device="npu")
    y = torch.empty((3, 67, d), dtype=x.dtype, device=x.device)
    for t, o in [(x, y), (y, torch.empty_like(x))]:
        transpose_vision_groups(t, out=o)
        assert torch.equal(o, t.transpose(0, 1))
print("transpose widths 1..1024 both directions exact")
for bits in [1, 8, 16, 22, 30, 31]:
    x = torch.randint(0, 256, (9, 2049), device="npu", dtype=torch.uint8)
    ix = torch.randint(-2, 10, (5, 13), device=x.device, dtype=torch.int32)
    w = torch.randint(-700000, 700000, ix.shape, device=x.device, dtype=torch.int32)
    y = resample_rows_u8(x, ix, w, precision_bits=bits)
    total = (
        x.cpu().long()[ix.cpu().long().clamp(0, 8)] * w.cpu().long().unsqueeze(-1)
    ).sum(0)
    expected = ((total + (1 << (bits - 1))) >> bits).clamp(0, 255).byte()
    assert torch.equal(expected, y.cpu()), bits
print("signed resample vs CPU int64 exact")
