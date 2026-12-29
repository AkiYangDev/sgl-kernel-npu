# SPDX-License-Identifier: Apache-2.0
"""Reproduce the isolated vision timings with one visible NPU and an installed wheel."""

import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.implementation.triton.multimodal import vision as kernels
from sgl_kernel_npu.operators.multimodal import vision as ops
from sgl_kernel_npu.operators.utils.registry import get_impl_by_name

torch.manual_seed(1291)
npu = torch.npu
sync = npu.synchronize
bf = torch.bfloat16


def rand(*shape, dtype=bf):
    return torch.randn(shape, device="npu", dtype=dtype)


def measure(fn, n):
    sync()
    t = time.perf_counter_ns()
    for _ in range(n):
        fn()
    sync()
    return (time.perf_counter_ns() - t) / 1000 / n


results = {}


def report(name, times):
    results[name] = times
    print(name, {k: round(statistics.median(v), 3) for k, v in times.items()})


def pair(name, a, b):
    torch.testing.assert_close(a(), b(), atol=0, rtol=0)
    for _ in range(5):
        a()
        b()
    times = {"native": [], "triton": []}
    for _ in range(5):
        for key, fn in [("native", a), ("triton", b), ("triton", b), ("native", a)]:
            times[key].append(measure(fn, 20))
    report(name, times)


def test(name, *args, out=None, **kw):
    def bind(impl):
        opts = kw.copy()
        if out is not None:
            opts["out"] = (
                tuple(torch.empty_like(i) for i in out)
                if isinstance(out, tuple)
                else torch.empty_like(out)
            )
        return partial(getattr(ops, name), *args, impl=impl, **opts)

    pair(name, bind("torch_native"), bind("triton"))


def operators():
    t = 1564
    x = rand(t, 1024)
    b = rand(t, 1024)
    mean = x.float().square().mean(-1, keepdim=True)
    w = rand(1024, dtype=torch.float32)
    angle = rand(t, 32, dtype=torch.float32)
    test(
        "split_qkv_rope",
        rand(t, 3072),
        angle.cos(),
        angle.sin(),
        out=(x.view(t, 16, 64),) * 3,
    )
    test("packed_silu_mul", rand(t, 5632), out=rand(t, 2816))
    test("add_residual_square", x, b, out=(x, x.float()))
    test("rmsnorm_from_mean_square", x, mean, w, 1e-6, out=x)
    if kernels._ARCH22:
        test("add_rmsnorm", x, b, w, 1e-6, out=(x, x))
        test("transpose_vision_groups", x.view(t, 4, 256), out=rand(4, t, 256))
        img = torch.randint(0, 256, (1700, 4620), device="npu", dtype=torch.uint8)
        ids = torch.randint(0, 1700, (8, 1092), device="npu", dtype=torch.int32)
        weights = torch.randint(
            -262144, 524288, ids.shape, device="npu", dtype=torch.int32
        )
        test("resample_rows_u8", img, ids, weights, precision_bits=22)


def check_streams():
    x = rand(17, 512)
    dst = rand(17, 256)
    ops.packed_silu_mul(x, out=dst)
    sync()
    streams = [npu.Stream(), npu.Stream()]
    for s in streams:
        with npu.stream(s):
            ops.packed_silu_mul(x, out=dst)
        s.synchronize()
        g = npu.NPUGraph()
        with npu.graph(g, stream=s, auto_dispatch_capture=True):
            ops.packed_silu_mul(x, out=dst)
        sync()
        for _ in range(3):
            x.normal_()
            dst.zero_()
            sync()
            g.replay()
            sync()
            expected = ops.packed_silu_mul(x, impl="torch_native")
            torch.testing.assert_close(dst, expected, atol=0, rtol=0)
    print("2 streams, 6 changed-input replays OK")


def launcher():
    """Compare raw dispatch on the current device, keeping the grid and tile fixed."""
    actual = kernels._launch

    def jit(k, grid, args, *constants):
        k[grid](*args, *constants, **kernels._LAUNCH_OPTIONS)

    def old(k, grid, args, *constants):
        kernels._launcher(k, args[0].device, constants)(grid, args)

    for n in (1, 1564, 8580):
        x = rand(n, 1024)
        branch = rand(n, 1024)
        buffers = rand(n, 1024), rand(n, 1024, dtype=torch.float32)
        fn = partial(kernels.add_residual_square, x, branch, out=buffers)
        variants = [("jit", jit), ("previous", old), ("guarded", actual)]
        times = {key: [] for key, _ in variants}
        for _, impl in variants:
            kernels._launch = impl
            for _ in range(5):
                fn()
        for _ in range(5):
            for key, impl in variants + variants[::-1]:
                kernels._launch = impl
                times[key].append(measure(fn, 64))
        report("add_residual_square_" + str(n), times)
    kernels._launch = actual


def graph_call(fn):
    stream = npu.Stream()
    stream.wait_stream(npu.current_stream())
    with npu.stream(stream):
        for _ in range(3):
            fn()
    sync()
    g = npu.NPUGraph()
    with npu.graph(g, stream=stream, auto_dispatch_capture=True):
        for _ in range(32):
            fn()
    sync()
    return g.replay


def layouts():
    # TP4 local row counts for QKV packing and context restoration.
    for rows in (388, 392, 2148):
        for src, dst in [
            ((3 * rows, 4, 256), (4, 3 * rows, 256)),
            ((4, rows, 256), (rows, 4, 256)),
        ]:
            x = rand(*src)
            ref, out = rand(*dst), rand(*dst)
            name = "x".join(map(str, src))
            native = partial(
                get_impl_by_name("multimodal.transpose_vision_groups", "torch_native"),
                x,
                out=ref,
            )
            triton = partial(
                get_impl_by_name("multimodal.transpose_vision_groups", "auto"),
                x,
                out=out,
            )
            pair(name + "_eager", native, triton)
            a = graph_call(native)
            b = graph_call(triton)
            x.normal_()
            sync()
            a()
            b()
            sync()
            torch.testing.assert_close(out, x.transpose(0, 1), atol=0, rtol=0)
            torch.testing.assert_close(ref, out, atol=0, rtol=0)
            pair(name + "_graph32", a, b)


if __name__ == "__main__":
    check_streams()
    operators()
    launcher()
    if kernels._ARCH22:
        layouts()
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
