# Why Ascend 950DT keeps the original image reduction

[Kernel revision](https://github.com/AkiYangDev/sgl-kernel-npu/commit/47f1b8d1a2daf754b84f517ad40b2ddb7f62713a) · [SGLang consumer](https://github.com/sgl-project/sglang/blob/510b718fe72c536f789f87d50e9b6b480d9cf9ec/python/sglang/srt/hardware_backend/npu/dsv4/vision_blocks.py#L69-L110) · [Diagnostic](probe.py) · [Raw counts](probe.json)

The reference adds the two BF16 inputs, squares the rounded residual in FP32, computes the FP32 mean over each row of the original image, then applies the inverse RMS and channel weights. The sharded comparison uses a prefix of the **same input**. Only the number of rows visible to the reduction changes. This is a synthetic operator comparison with no communication, checkpoint or server.

| Image rows | Rows checked per seed | BF16 elements | Local mean differences | Local BF16 differences | Fused vs local BF16 | Fused vs full BF16 | Split vs full BF16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,564 | 1,564 | 12,812,288 | 0 | 0 | 2 | 2 | 0 |
| 1,564 | 388 | 3,178,496 | 0 | 0 | 1 | 1 | 0 |
| 8,580 | 8,580 | 70,287,360 | 0 | 0 | 196 | 196 | 0 |
| 8,580 | 2,148 | 17,596,416 | 5,814 | 46 | 2 | 46 | 0 |

The five rightmost columns count unequal elements summed over eight seeds (1214–1221). Width is 1,024 and epsilon is 1e-6. Local mean differences count FP32 rows. The split path also matched all full-image means. BF16 differences count individual output elements. Equal mismatch counts do not imply identical mismatches. No tolerances are applied.

- **Local** uses PyTorch on the visible rows only. The reference uses the full image, then slices the result.
- **Fused** directly invokes the internal Triton implementation for diagnosis. It does not enable the public arch35 registration.
- **Split** calls the registered residual and square operator, computes the mean with the original image dimensions, and applies the registered scaling operator to the local rows. The unused rows in the square buffer are zero. The script separately checks the residuals and squares exactly.

These observations apply to the tested shapes and software. They do not imply a hardware limitation or a universal row threshold.

## Reproduce

Use the [selective wheel build instructions](../vision-split/README.md#reproduction) with the kernel revision linked above. Both devices used CANN 9.3.0.P250, Python 3.12.16, PyTorch 2.13.0+cpu and Triton 3.6.0. torch_npu was 2.13.0.post1 on 910C and 2.13.0.post1+dev20261216 on 950DT. We used a C++20 Triton launcher in the temporary runtime. On 950DT run the following with the installed wheel and this directory as the working directory.

```bash
python3 probe.py probe.json
```

## Operator regression

[910C results](910c-pytest.txt) · [950DT results](950dt-pytest.txt) · [Full collection](cases.txt)

From the kernel repository root, run in Bash. The first command covers the framework. The default vision suite excludes seven supplementary checks. The next two directions include them. The last invocation verifies that disabling accuracy allows a missing reference.

```bash
python3 -m pytest -q -rs --tb=short tests/python/framework/operator_framework
files=(tests/python/operators/multimodal/test_{add_residual_square,add_rmsnorm,packed_silu_mul,resample_rows_u8,rmsnorm_from_mean_square,split_qkv_rope,transpose_vision_groups}.py)
python3 -m pytest -q -rs --tb=short --enable-perf=false "${files[@]}"
python3 -m pytest -q -rs --tb=short --enable-perf=false -m '' "${files[@]}"
python3 -m pytest -q -rs --tb=short --enable-perf=false -m '' --impl=torch_native --impl-ref=triton "${files[@]}"
python3 -m pytest -q --tb=short --enable-perf=false --skip-acc-check=true --impl=triton --impl-ref=unused "${files[@]}"
```
