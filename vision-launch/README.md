# Vision operator validation

[Kernel revision 25b7b0c](https://github.com/AkiYangDev/sgl-kernel-npu/commit/25b7b0cc6f56bd8ec83b146b7ff7906b95ca2c49) · [PR #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291)

The two selective wheels were built from Git tree `e10a8e4cbaf61aaad7d1b5ff08f02e2d1c78292e`. Each test ran from a clean install directory. The benchmark uses local tensors on one NPU, without SGLang, HCCL or model weights.

| Hardware | CANN | Python | PyTorch | torch_npu | Triton | Data |
| --- | --- | --- | --- | --- | --- | --- |
| Ascend 910C | 9.3.0.P250 | 3.12.16 | 2.13.0+cpu | 2.13.0.post1 | 3.6.0 | [Timings](910c.json) · [pytest excerpts](910c-pytest.txt) |
| Ascend 950DT | 9.3.0.P250 | 3.12.16 | 2.13.0+cpu | 2.13.0.post1+dev20261216 | 3.6.0 | [Timings](950dt.json) · [pytest excerpts](950dt-pytest.txt) |

## Reproduction

Use a fresh checkout of the linked revision and an isolated CANN development environment with PyTorch, torch_npu, Triton Ascend and pytest installed. Set `ARCH=3510` on Ascend 950DT. The host target packages the Python operators without building unrelated native kernels. This does not test a full release wheel.

```bash
ARCH=2201
python3 setup.py --arch-version "$ARCH" --ops transfer_mamba_state --without-third-party -j 4
work=$(mktemp -d)
python3 -m pip install --no-index --no-deps --target "$work/pkg" output/*.whl
export PYTHONPATH="$work:$work/pkg:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2
cat > "$work/sitecustomize.py" <<'PY'
import ctypes, os, torch
ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib/libtorch_python.so"),
            mode=ctypes.RTLD_GLOBAL)
PY
python3 -c 'import sgl_kernel_npu,torch;print(sgl_kernel_npu.__file__,torch.npu.device_count())'
test_file=tests/python/operators/multimodal/test_vision.py
python3 -m pytest -q -rs --tb=short --enable-perf=false -m '' "$test_file"
python3 -m pytest -q -rs --tb=short --enable-perf=false --impl=torch_native --impl-ref=triton "$test_file"
```

Check that the printed path is under `$work/pkg`. Our disposable test containers loaded libtorch_python globally and used C++20 instead of the environment's C++17 default for the Triton launcher. These toolchain adjustments are external to the PR.

The first command includes the two extra checks. Ascend 910C had two visible devices and passed all 60 tests. Ascend 950DT had one visible device, passed 40, and skipped 19 arch22-only cases and one two-device case. The second command uses the repository's default marker filter. It passed 58 on 910C and 39 on 950DT with 19 architecture skips. The implementation flags apply to harness comparisons. Targeted tests also call explicit implementations. The warning on 910C concerns base-format allocation in torch_npu.

## Timings

Run [bench.py](bench.py) in the same environment with `python3 /path/to/bench.py results.json`. The script also replays a cached SiLU launch with three changed inputs on each of two capture streams. It checks outputs against the reference with zero absolute and relative tolerance.

Each JSON array contains ten **batch means in microseconds**. Take its median. Timing uses the host clock with device synchronization before and after each batch. It includes dispatch and device work. Warmup, graph capture and the initial compilation are outside the timed window.

- Public operators use five warmups per arm, then five ABBA cycles with 20 invocations per batch. Buffers are preallocated when the API accepts them. The BF16 cases have 1,564 rows and 1,024 channels, with 16 heads of width 64 for QKV and two halves of width 2,816 for SiLU. The row filter maps a synthetic 1,700 × 4,620 byte matrix to 1,092 rows using eight signed taps and 22 fractional bits. The eager reference gathers each tap separately. This comparison measures one filtering pass.
- Keys ending in `_1`, `_1564` or `_8580` compare launchers for residual addition and square, with 1,024 channels. Each batch runs 64 calls to the same implementation. Five cycles run JIT, previous cache, guarded cache and then the reverse order. All three run on the current device. The benchmark temporarily replaces the internal dispatch function in its own process.
- Layout keys are input shapes. They exercise direct registered implementations, as in the SGLang caller. Each `_eager` call does one transpose. Each `_graph32` replay does 32 transposes of the same shape and buffers. Check the two arms within the same mode. A replay does not include the rest of a vision block or any communication.

```bash
python3 - <<'PY'
import json
from statistics import median
for path in ("910c.json", "950dt.json"):
    with open(path) as source:
        for case, arms in json.load(source).items():
            print(path, case, {name: round(median(values), 3) for name, values in arms.items()})
PY
```
