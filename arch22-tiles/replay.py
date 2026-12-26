import csv
import statistics as st

import torch
import torch_npu  # noqa: F401

import old32
from sgl_kernel_npu.implementation.triton.multimodal import vision as ops

f = open("replay-run.csv", "w", newline="")
writer = csv.writer(f)
writer.writerow(["op", "tokens", "heads", "revision", "replay", "us_per_call"])
torch.npu.set_device(0)
print(ops.__file__, ops._ARCH22, ops._SCALE_ROWS, flush=True)
torch.manual_seed(32)


def rand(*s, dt=torch.bfloat16):
    return torch.randn(*s, dtype=dt, device="npu")


def trial(name, sizes, call):
    graphs = []
    ref = None
    for n in sizes:
        fn = call(n)
        y = fn()
        if ref is None:
            ref = tuple(z.clone() for z in y)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(30):
                o = fn()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(o, ref, rtol=0, atol=0)
        graphs.append((graph, o, stream, []))
    for i in range(22):
        for g, o, s, samples in graphs if i % 2 == 0 else reversed(graphs):
            a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            if i > 1:
                samples.append(a.elapsed_time(b) * 1000 / 30)
    for n, e in zip(sizes, graphs):
        writer.writerows([*name, n, i, t] for i, t in enumerate(e[3]))
    f.flush()
    print(
        "TIMING",
        name,
        [(n, round(st.median(e[3]), 3)) for n, e in zip(sizes, graphs)],
        flush=True,
    )


sizes = ["063bc97", "candidate"]
for t in [196, 388, 1564, 2148, 8580]:
    for h in [2, 4, 16] if t == 1564 else [16]:
        x = rand(t, 3 * h * 64)
        a = rand(t, 32, dt=torch.float32)
        c = a.cos()
        s = a.sin()
        out = tuple(rand(t, h, 64) for _ in range(3))

        def make(n):
            impl = ops if n == sizes[1] else old32
            return lambda: impl.split_qkv_rope(x, c, s, out=out)

        trial(("qkv", t, h), sizes, make)
    x = rand(t, 1024)
    z = rand(t, 1024)
    w = rand(1024, dt=torch.float32)
    means = x.float().square().mean(-1, keepdim=True)

    def make(n):
        impl = ops if n == sizes[1] else old32
        return lambda: (impl.rmsnorm_from_mean_square(x, means, w, 1e-6, out=z),)

    trial(("scale", t, ""), sizes, make)
f.close()
print("COMPLETE")
