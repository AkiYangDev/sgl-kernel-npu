# Ascend 950DT vision dispatch and buffer reuse

Run `python3 verify.py` here with Python 3.10+ to recompute P50 from the raw samples. This directory uses SGLang `1227ae3151` and sgl-kernel-npu `3990aec4f3`. The MindStudio capture one level up predates this revision.

## One device

Each of `ab.json` and `repeat.json` records an independent process. Each loads the same DS1214 weights and runs three paths on the same prepared grid and device patches. The native and fused paths use the current SGLang harness. The previous path loads the earlier block loop, operator registry, wrappers and Triton implementation in a separate Python namespace within the same process.

- **before** uses the native SGLang tower.
- **previous** uses SGLang `70012f97e8` and sgl-kernel-npu `2038e66e9c` for the fused blocks.
- **after** uses the revised block loop and installed wheel.

The timer spans patch embedding, 32 blocks, final normalization and device synchronization. Four warmups per arm precede the six permutations of the three paths, each with five calls per arm. Pool the 60 samples per arm across both runs. All outputs passed zero-tolerance comparisons against native at both tower output and complete image embedding. No graph, image cache, profiler or text generation was timed. The single and large JPEG inputs use 34 × 46 and 78 × 110 patches respectively.

## Two devices

The two `tp2-*.json` files contain per-rank synchronized times in milliseconds, grouped as [world size, replay enabled, samples]. The input starts **after** patch embedding. The timer includes 32 blocks, normalization and HCCL gathers for the 4,284 and 4,296 query rows. The harness supplied the agreed split directly. Each of six rounds alternates which arm goes first, with one untimed call followed by six timed calls per arm.

Both ranks checked eager, two warmups, graph capture, replay with a different image and transposed grid, then replay of the original. The full output on each rank matched the unsharded native tower at every step. The saved first capture output was unchanged after replay. This does not exercise scheduler agreement or HTTP serving.

## Operator timings

The CSVs contain mean device task time in microseconds from the repository harness, with five warmups and five active iterations. The profiling directory column records the ephemeral container output location. These measurements exclude host dispatch overhead.

All tests used Ascend 950DT (9572), CANN 9.3.0.P250, torch 2.13.0, torch_npu 2.13.0.post1+dev20261216 and triton-ascend 3.6.0.post3. The harness preloaded libtorch_python and used C++20 for Triton launchers.
