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
import old_ops  # noqa: F401
from sgl_kernel_npu.implementation.triton.multimodal import _utils
import sgl_kernel_npu.operators.multimodal as ops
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
    times = {"before": [], "after": []}
    for _ in range(5):
        for key, fn in [("before", a), ("after", b), ("after", b), ("before", a)]:
            times[key].append(measure(fn, 128))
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
        prefix = "multimodal.before_" if impl == "before" else "multimodal."
        fn = get_impl_by_name(prefix + name, "auto")
        return partial(fn, *args, **opts)

    pair(name, bind("before"), bind("after"))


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
    if _utils._ARCH22:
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


if __name__ == "__main__":
    check_streams()
    operators()
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
