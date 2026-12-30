# SPDX-License-Identifier: Apache-2.0

import torch, torch_npu, time, json, statistics
from sgl_kernel_npu.operators.multimodal import (
    add_rmsnorm,
    resample_rows_u8,
    transpose_vision_groups,
)
from sgl_kernel_npu.implementation.triton.multimodal.add_rmsnorm import (
    _select_grid_reduction,
    grid_add_rmsnorm,
)

torch.manual_seed(1214)
device = "npu"
stream = torch.npu.Stream()


def rand(*shape):
    return torch.randn(shape, device=device, dtype=torch.bfloat16)


def pair(y):
    return y if isinstance(y, tuple) else (y,)


def exact(a, b):
    for dst, ref in zip(pair(a), pair(b), strict=True):
        torch.testing.assert_close(dst, ref, atol=0, rtol=0)


def graph(fn, n):
    stream.wait_stream(torch.npu.current_stream())
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream, auto_dispatch_capture=True):
        for _ in range(n):
            y = fn()
    return g, y


def latency(fn, n):
    torch.npu.synchronize()
    t = time.perf_counter_ns()
    for _ in range(n):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - t) / 1000 / n


def measure(name, f, g, n):
    a, b = f(), g()
    exact(a, b)
    data = {}
    for kind in ["eager", "graph"]:
        if kind == "graph":
            gf, a = graph(f, n)
            gg, b = graph(g, n)
            f, g = gf.replay, gg.replay
            f()
            g()
            torch.npu.synchronize()
            exact(a, b)
        for _ in range(5):
            f()
            g()
        times = [[], []]
        for i in range(21):
            for j in (i % 2, 1 - i % 2):
                times[j].append(
                    latency((f, g)[j], max(1, 48 // n) if kind == "graph" else n)
                )
        data[kind] = times
        print(
            name,
            kind,
            "us",
            n if kind == "graph" else 1,
            [round(statistics.median(v), 2) for v in times],
        )
    results[name] = data
    json.dump(results, open("operator-run.json", "w"))


results = {}
w = torch.randn(1024, device=device)
for rows in [1564, 8580, 2148, 512]:
    x = rand(rows, 1024)
    b = rand(rows, 1024)
    a = (torch.empty_like(x), torch.empty_like(x))
    y = (torch.empty_like(x), torch.empty_like(x))

    def native():
        return add_rmsnorm(x, b, w, 1e-6, out=a, impl="torch_native")

    def auto():
        return add_rmsnorm(x, b, w, 1e-6, out=y)

    native()
    auto()
    _select_grid_reduction.cache_clear()
    for cold in [True, False]:
        g, actual = graph(auto, 1)
        for _ in range(3):
            x.normal_()
            b.normal_()
            g.replay()
            torch.npu.synchronize()
            exact(actual, native())
        if cold:
            assert _select_grid_reduction.cache_info().currsize == 0
        exact(auto(), native())
        assert _select_grid_reduction.cache_info().currsize == 1
    print(
        rows,
        "cold,hot replay exact; fused:",
        grid_add_rmsnorm(x.device, rows, 1024) is not None,
    )
    measure("norm" + str(rows), native, auto, 8)
for shape in [(1164, 4, 256), (4, 388, 256), (6444, 4, 256), (4, 2148, 256)]:
    x = rand(*shape)
    a = torch.empty_like(x.transpose(0, 1).contiguous())
    y = torch.empty_like(a)
    measure(
        "transpose" + str(shape),
        lambda: transpose_vision_groups(x, out=a, impl="torch_native"),
        lambda: transpose_vision_groups(x, out=y),
        32,
    )
for h, c, k, r in [(2400, 5100, 7, 1540), (1700, 4620, 7, 1092)]:
    x = torch.randint(0, 256, (h, c), dtype=torch.uint8, device=device)
    idx = torch.randint(-2, h + 2, (k, r), dtype=torch.int32, device=device)
    lim = (1 << 22) // k
    wt = torch.randint(-lim, lim, (k, r), dtype=torch.int32, device=device)
    measure(
        "resample" + str(h),
        lambda: resample_rows_u8(x, idx, wt, precision_bits=22, impl="torch_native"),
        lambda: resample_rows_u8(x, idx, wt, precision_bits=22),
        4,
    )
print("DONE")
