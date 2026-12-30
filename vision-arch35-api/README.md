# Vision operators and image resize on arch35

[Kernel revision](https://github.com/AkiYangDev/sgl-kernel-npu/commit/d29be53824e9cdb9111a0a124d9ee6eedd9bc5c1) · [SGLang revision](https://github.com/AkiYangDev/sglang/commit/4e6376a18c5e79007e2e7335337ce568aaac3da5)

The operator and resize runs used separate single-device 950DT hosts with CANN 9.3.0.P250, Python 3.12.16, PyTorch 2.13.0, torch_npu 2.13.0.post1 and Triton plugin 3.6.0.post3. The SGLang revision includes a deployment guide correction after the test. The Python sources match the tested versions. Use the SGLang revision above with this wheel. Older callers that apply a direct RMSNorm to local rows can change BF16 results.

## Reproduce

Install the selective wheel as described in [the kernel PR](https://github.com/sgl-project/sgl-kernel-npu/pull/1291#reproduce-the-checks) and use the matching SGLang checkout. Expose one device. The test environment loaded `libtorch_python.so` with `ctypes.RTLD_GLOBAL` before importing the wheel and used C++20 for Triton host extensions.

```bash
python3 accuracy.py
python3 operators.py
SGLANG_NPU_VIT_FUSION=1 python3 resize.py
```

The scripts are formatted copies of the test harnesses. Reruns write `operator-run.json` and `resize-run.json` separately from the original samples. Timings include host dispatch and device synchronization at batch boundaries. All tables show medians across 21 paired rounds in microseconds after warmup. One round in each configuration uses the same inputs. The order alternates. These tests exclude model serving and first-use compilation.

## SGLang resize

[Original resize samples](resize.json) use the input and output width and height as keys. Each pair stores fusion off, then fusion on. Each sample averages eight calls after five warmups per setting, with cached coefficients. Both settings matched Pillow bicubic byte for byte in all six cases. The timed region starts with uint8 RGB on device and includes the required transposes. It ends before padding and patch packing.

| Input → output | Off (µs) | On (µs) | Reduction |
| --- | ---: | ---: | ---: |
| 574 × 424 → 644 × 476 | 316.56 | 129.81 | 59.0% |
| 2400 × 1700 → 1540 × 1092 | 692.42 | 309.82 | 55.3% |
| 2400 × 1700 → 1540 × 1700 | 477.69 | 219.07 | 54.1% |
| 2400 × 1700 → 2400 × 1092 | 362.20 | 105.36 | 70.9% |
| 1280 × 720 → 1008 × 560 | 357.00 | 131.75 | 63.1% |
| 512 × 512 → 448 × 448 | 327.51 | 127.05 | 61.2% |

## Standalone operators

[Original operator samples](operators.json) store `torch_native` then `auto` within each mode. Eager numbers are per call. Graph numbers are per replay of the specified number of operations on the same inputs. They exclude attention and communication. The two modes use different units of work.

| Case | Native eager | Auto eager | Calls per graph | Native replay | Auto replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| `norm1564` | 138.95 | 36.88 | 8 | 327.95 | 106.13 |
| `norm8580` | 134.23 | 38.29 | 8 | 899.75 | 232.32 |
| `norm2148` | 128.75 | 35.19 | 8 | 333.75 | 86.27 |
| `norm512` | 130.73 | 78.28 | 8 | 223.96 | 95.43 |
| `transpose(1164, 4, 256)` | 18.97 | 23.91 | 32 | 138.05 | 124.81 |
| `transpose(4, 388, 256)` | 18.34 | 23.58 | 32 | 328.20 | 303.57 |
| `transpose(6444, 4, 256)` | 18.63 | 23.91 | 32 | 284.42 | 231.48 |
| `transpose(4, 2148, 256)` | 18.64 | 23.69 | 32 | 366.72 | 343.60 |
| `resample2400` | 333.73 | 125.30 | 4 | 1715.08 | 444.93 |
| `resample1700` | 332.65 | 94.33 | 4 | 1415.80 | 323.17 |

Normalization uses 1,024 channels. The 512-row case uses the split path. Each resize filter uses seven taps and 22 fractional bits. The 2,400-row case produces 1,540 rows of 5,100 bytes, and the 1,700-row case produces 1,092 rows of 4,620 bytes. Group transposes took longer in eager mode in all four cases. Replays were faster in these isolated measurements.

## Accuracy

On 36 grids, 18 selected a fused reduction and 18 used the split path. Both epsilons and in-place residual reuse matched the native reference for 322,021,376 BF16 normalized elements. Both transpose directions matched for 11 power-of-two widths from 1 through 1,024. Signed filters with 1, 8, 16, 22, 30 and 31 fractional bits matched an independent CPU int64 reference.

The operator run also changes the input before replay for 512, 1,564, 2,148 and 8,580 rows. Both cold and warm captures matched the native outputs.

## Grid selection cost

Run `python3 selector.py` with one visible device. The [script](selector.py) writes `selector-run.json`. [Original samples](selector.json) came from the same environment as the resize run, using the same installed wheel. The follow-up at [1874f96d](https://github.com/AkiYangDev/sgl-kernel-npu/commit/1874f96d129396ec5b8aa2dc5b18803853367fb6) changes only tests compared with the revision above.

After five warmup calls per shape, alternate 21 pairs of single, synchronized calls. Clear only the reduction selector cache before the miss, outside the timed region. Each call includes a final device synchronization. Inputs, output buffers, compiled kernels and sample generation stay warm. Both BF16 outputs match the PyTorch reference at zero tolerance. These measurements exclude JIT compilation and do not measure server cold start.

| Rows × 1,024 channels | Selected path | Cache miss (µs) | Cache hit (µs) |
| ---: | --- | ---: | ---: |
| 1,564 | Fused | 200.36 | 64.10 |
| 8,580 | Fused | 236.06 | 86.45 |
| 512 | Split | 229.11 | 103.14 |

The first eligible direct call probes a full FP32 grid and reads 64 row means back to the host. At 8,580 rows the grid alone holds 33.52 MiB. A cached split decision avoids probing again, but the split implementation still writes the FP32 squares for the mean. Per-call synchronization makes these numbers different from the batched eager timings above.
