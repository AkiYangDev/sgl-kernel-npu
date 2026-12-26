# Ascend 910C vision operator measurements

These samples compare [the original PR head](https://github.com/AkiYangDev/sgl-kernel-npu/commit/063bc97eb0d888039b80a5184288667a7788f0ce) with [the candidate](https://github.com/AkiYangDev/sgl-kernel-npu/commit/7b374186dc84ee60b14b81fe4ef6fa104bbec525). Run `python3 verify.py` to recompute the paired medians and latency changes. All timings use one Ascend 910C, CANN 9.3.0.P250 B221, PyTorch 2.15.0 and torch_npu 2.15.0.dev20261120. Both revisions used Python sources over the installed package and C++20 Triton launchers.

## Replaying one operation

[replay.csv](replay.csv) contains 20 event measurements per shape and revision after two warmups. Each graph replays 30 calls on the same input and output buffers. The two graphs alternate order each round. The times are microseconds per call, excluding graph capture. All eager and replay outputs were compared to the old eager result at zero tolerance. The paired cases use QKV head dimension 64 and RMSNorm width 1,024. Norm excludes the preceding reduction.

To reproduce with the candidate installed, check out its repository root, put the previous module next to the benchmark in a scratch directory, then run [replay.py](replay.py) there on an idle device.

```bash
git show 063bc97eb0d888039b80a5184288667a7788f0ce:python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/multimodal/vision.py > "$scratch/old32.py"
python3 "$scratch/replay.py"
```

## Repository profiler

[triton.csv](triton.csv) and [torch_native.csv](torch_native.csv) contain the nine timed cases per implementation on the candidate. The harness first verifies accuracy, then reports average summed device task time over five active iterations following five warmups. Machine-specific fields and output directories have been omitted. Run the two profiler commands in [the PR](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) from the kernel repository root.

## SGLang integration

[embeddings.csv](embeddings.csv) measures the effect of switching only the Triton implementation in [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) with the same 266 DeepSeek-V4.1-Flash-1214 vision tensors. The single-rank timer starts after the image processor returns. It covers `encode_image_spans` through device synchronization, including patch materialization, the tower, the aligner and span packing. Graph capture, embedding reuse, profiling and text generation were off. Each input runs independently, in ABBA order, with four warmups and 14 measured invocations per revision. Inputs are a 574 × 424 JPEG, two JPEGs (cat and dog), and a 2400 × 1700 JPEG.

Both implementations matched the unfused NPU tower at zero tolerance on ten cases covering single images, odd dimensions, JPEG, PNG, pairs and triples. The small single-image result is flat. These measurements do not establish a serving throughput change.
