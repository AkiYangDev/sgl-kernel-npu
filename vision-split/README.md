# Vision operator split and backend selection

[Kernel #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) · [Kernel revision](https://github.com/AkiYangDev/sgl-kernel-npu/commit/0b87ee3174f6cdf6255bbbfa416beb4a65e2b397) · [SGLang caller](https://github.com/AkiYangDev/sglang/commit/510b718fe72c536f789f87d50e9b6b480d9cf9ec)

We built selective wheels from Git tree `084a1337bfc7cecec0638d10453fa7ed6a6a3133`. Both runs used CANN 9.3.0.P250, Python 3.12.16, PyTorch 2.13.0+cpu and Triton 3.6.0. We used torch_npu 2.13.0.post1 on Ascend 910C and 2.13.0.post1+dev20261216 on Ascend 950DT. We loaded libtorch_python globally and used C++20 for the Triton launcher in the test environment. This covers the Python operators in a selective build. Full release packaging and server inference were outside this check.

| Device | Auto vs PyTorch | PyTorch vs Triton | Accuracy off, unused reference | SGLang |
| --- | --- | --- | --- | --- |
| [910C](910c-pytest.txt) | 67 passed | 67 passed | 56 passed, 9 skipped, 2 deselected | 19 passed, 21 subtests passed, 1 skipped |
| [950DT](950dt-pytest.txt) | 44 passed, 23 skipped | 44 passed, 23 skipped | 37 passed, 28 skipped, 2 deselected | 16 passed, 19 subtests passed, 4 skipped |

The first two runs include extra checks. The third disables accuracy and performance checks. It exercises backend selection and skips manual correctness comparisons. Two devices were visible on 910C and one on 950DT. Both ran the [example](example.py).

## Reproduction

Run in Bash from a clean kernel checkout. Use `ARCH=3510` for 950DT. Save the scripts here outside the checkout and set `EVIDENCE` to that directory.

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
python3 "$EVIDENCE/example.py"
files=(tests/python/operators/multimodal/test_{add_residual_square,add_rmsnorm,packed_silu_mul,resample_rows_u8,rmsnorm_from_mean_square,split_qkv_rope,transpose_vision_groups}.py)
python3 -m pytest -q -rs --tb=short --enable-perf=false -m '' "${files[@]}"
python3 -m pytest -q -rs --tb=short --enable-perf=false -m '' --impl=torch_native --impl-ref=triton "${files[@]}"
python3 -m pytest -q --tb=short --enable-perf=false --skip-acc-check=true --impl=triton --impl-ref=unused "${files[@]}"
```

In the corresponding SGLang checkout with the new wheel installed, run the caller tests.

```bash
python3 -m pytest -q -rs --tb=short test/registered/npu/accuracy/test_npu_vision_blocks.py test/registered/unit/npu/moe/test_npu_topk.py::TestVisionTopk
```

## Before and after the file split

The [benchmark](bench.py) binds the registered `auto` implementations once, like the SGLang caller. We load [the previous version](https://github.com/AkiYangDev/sgl-kernel-npu/commit/f90cac631cf3b2a2b79ecf6057686be58f557fac) in the same process under a different registry prefix. Only the import paths and registry names change for the baseline. Each pair uses identical inputs and separate output buffers. Each operator must match exactly before timing starts.

For each version we report the median of ten synchronized batches of 128 calls, in microseconds per call. We alternate in ABBA order after five warmups per version. These wall times include Python dispatch. They do not measure model latency or isolate device execution. The row-filter microbenchmark uses eight taps. The default profiler cases below use seven.

[910C raw samples](910c.json) · [950DT raw samples](950dt.json)

| Ascend | Operator | Before (µs) | After (µs) | Change |
| --- | --- | ---: | ---: | ---: |
| 910C | `split_qkv_rope` | 30.101 | 30.129 | +0.09% |
| 910C | `packed_silu_mul` | 24.921 | 24.866 | -0.22% |
| 910C | `add_residual_square` | 28.582 | 28.461 | -0.43% |
| 910C | `rmsnorm_from_mean_square` | 28.710 | 28.344 | -1.28% |
| 910C | `add_rmsnorm` | 30.005 | 29.899 | -0.35% |
| 910C | `transpose_vision_groups` | 26.594 | 26.495 | -0.37% |
| 910C | `resample_rows_u8` | 187.440 | 187.401 | -0.02% |
| 950DT | `split_qkv_rope` | 20.291 | 20.154 | -0.67% |
| 950DT | `packed_silu_mul` | 20.358 | 20.473 | +0.56% |
| 950DT | `add_residual_square` | 19.128 | 18.889 | -1.25% |
| 950DT | `rmsnorm_from_mean_square` | 18.516 | 18.443 | -0.40% |

With the previous Git object available in the kernel checkout, prepare the two baseline modules and run the comparison.

```bash
old=f90cac631cf3b2a2b79ecf6057686be58f557fac
pkg=python/sgl_kernel_npu/sgl_kernel_npu
git show "$old:$pkg/implementation/triton/multimodal/vision.py" | sed 's/from \.\.\.\.operators\./from sgl_kernel_npu.operators./g' > "$work/old_vision.py"
git show "$old:$pkg/operators/multimodal/vision.py" | sed -e 's/from \.\.utils\./from sgl_kernel_npu.operators.utils./g' -e 's/from \.\.\.implementation.triton.multimodal import vision/import old_vision as vision/g' -e 's/"multimodal\./"multimodal.before_/g' > "$work/old_ops.py"
python3 "$EVIDENCE/bench.py" measurements.json
```

## Device profiling

On Ascend 910C, we ran [Triton](triton.csv) and [PyTorch](torch_native.csv) in both directions. We removed the temporary directory column from these harness CSVs. All 17 selected tests passed in each direction. Six per direction enable profiling. The reported microseconds are summed task durations divided by five active steps after five warmups. We independently summed all twelve profiler outputs to verify the CSVs. These measurements exclude host dispatch.

Run in the kernel checkout with the same Bash array defined above. Leave the performance flag unset so only the tests with profiling enabled collect device traces.

```bash
for pair in triton:torch_native torch_native:triton; do
    impl=${pair%:*}
    python3 -m pytest -q -rs -x --tb=short "${files[@]}" \
        -k 'test_resample_rows_u8 or test_transpose_vision_groups' \
        --impl="$impl" --impl-ref="${pair#*:}" \
        --prof-dir="$work/prof/$impl" --csv-path="$work/$impl.csv"
done
```
