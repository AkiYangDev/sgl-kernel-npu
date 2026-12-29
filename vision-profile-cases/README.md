# Ascend vision operator regression cases

[PR #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) · [Tested revision](https://github.com/AkiYangDev/sgl-kernel-npu/commit/f90cac631cf3b2a2b79ecf6057686be58f557fac) · [Test file](https://github.com/AkiYangDev/sgl-kernel-npu/blob/f90cac631cf3b2a2b79ecf6057686be58f557fac/tests/python/operators/multimodal/test_vision.py)

Using the [same build procedure and environments](../vision-launch/README.md), we rebuilt selective wheels from tree `afa3dd60306ae148a6166bb60cc2c70b022165b1` on CANN 9.3.0.P250. We installed each wheel in an empty directory and ran the [PR example](example.py) and both correctness commands. The test excerpts cover [Ascend 910C](910c-pytest.txt) and [Ascend 950DT](950dt-pytest.txt). The additional performance cases below target arch22 only.

## Reproduce the default profiling selection

Run from a clean checkout of the tested revision with the matching wheel installed. Keep the performance flag unset so each case uses its own setting.

```bash
file=tests/python/operators/multimodal/test_vision.py
for pair in triton:torch_native torch_native:triton; do
    impl=${pair%:*}
    python3 -m pytest -q -rs -x --tb=short "$file" \
        -k 'test_resample_rows_u8 or test_transpose_vision_groups' \
        --impl="$impl" --impl-ref="${pair#*:}" \
        --prof-dir="profiles/$impl" --csv-path="$impl.csv"
done
```

Both directions passed 10 tests each and profiled six each. [Triton CSV](triton.csv) and [PyTorch CSV](torch_native.csv) contain the repository harness results with the temporary profiling directory column removed. Every row passed zero-tolerance accuracy checks. With five warmups and five active steps, the harness reports the sum of device task durations divided by five. These values exclude host dispatch and have a different timing boundary from the [earlier synchronized wall-clock benchmark](../vision-launch/README.md).

## Inputs

- TP4 transpose cases pack QKV for exchange and restore context. The first rank holds 388 or 2,148 local rows. Both layouts keep 256 channels together. These are individual operations without HCCL.
- The filter shapes follow the horizontal and vertical passes for 2,400 × 1,700 RGB resized to 1,540 × 1,092, with seven taps and 22 fractional bits. Inputs, row indices and signed coefficients are synthetic. This tests the operator at the caller's shapes. It excludes image decoding, coefficient construction and padding.
- The reference is the eager implementation in this wheel. Filter results compare against its loop over taps, so the ratios do not represent full image preprocessing speedups.
