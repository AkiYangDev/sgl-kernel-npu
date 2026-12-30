# SPDX-License-Identifier: Apache-2.0

import torch, torch_npu, numpy as np, time, statistics, json
from PIL import Image
from sglang.srt.hardware_backend.npu.dsv4 import vision_preprocess as v
from sglang.srt.environ import envs

assert v._row_filter() is not None
torch.manual_seed(1214)


def us(fn):
    torch.npu.synchronize()
    t = time.perf_counter_ns()
    for i in range(8):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - t) / 8000


out = {}
for w, h, tw, th in [
    (574, 424, 644, 476),
    (2400, 1700, 1540, 1092),
    (2400, 1700, 1540, 1700),
    (2400, 1700, 2400, 1092),
    (1280, 720, 1008, 560),
    (512, 512, 448, 448),
]:
    x = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8, device="npu")
    ref = np.asarray(
        Image.fromarray(x.cpu().numpy()).resize((tw, th), Image.Resampling.BICUBIC)
    )

    def resize():
        return v._resize_image(x, th, tw, False)

    ts = [[], []]
    for j in range(2):
        with envs.SGLANG_NPU_VIT_FUSION.override(bool(j)):
            y = resize()
            print(w, h, tw, th, j, "PIL diff", np.count_nonzero(y.cpu().numpy() != ref))
            assert np.array_equal(y.cpu().numpy(), ref)
            for _ in range(5):
                resize()
    for i in range(21):
        for j in [i % 2, 1 - i % 2]:
            with envs.SGLANG_NPU_VIT_FUSION.override(bool(j)):
                ts[j].append(us(resize))
    key = str((w, h, tw, th))
    print(key, "us", [round(statistics.median(t), 2) for t in ts])
    out[key] = ts
    json.dump(out, open("resize-run.json", "w"))
