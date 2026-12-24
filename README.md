# Ascend 950DT • DeepSeek V4.1 ViT

Open the extracted `vision_ascend_pt` directory in MindStudio Insight and search the Timeline for `ViT 32 blocks`. Open the results in Find. Both rows come from one Level 1 CPU + NPU capture, with a device synchronization inside each marker. The ZIP contains the original exported database and kernel details CSV. The profiler warned about stopping in RECORD. Both complete markers, 32 attention calls and 129 matmuls per arm are present. This capture covers the small image only.

Run `python3 verify.py` here with Python 3.10 or later to recompute medians, marker durations and task counts. The script assigns kernel_details.csv rows by start time. The separate final-*.csv files contain the operator test harness results in microseconds.

- **before** runs SGLang's native ViT loop. **after** uses the opt-in fused path and the installed sgl-kernel-npu wheel. **inline** is the previous SGLang-local implementation at ab696980a3, measured as a migration control only.
- Both images use the cat JPEG, resized to 574 × 424 (single) and 2400 × 1700 (large) and saved at JPEG quality 90. The inputs to the timer are identical NPU patches and prepared grids per image. ViT._run_blocks includes patch embedding, all 32 blocks and final normalization. No aligner, decode, graph or image cache is timed.
- capture2.json records synchronized elapsed milliseconds outside the profiler. Each path runs four warmups and five consecutive iterations in each of the six permutations of the three paths. No samples are removed.

## SGLang rebase check

The paired capture and capture2.json were obtained on the SGLang code at 704f942d13. After rebasing onto 0c28cf6993 and integrating the upstream image cache, the same unprofiled harness produced rebased.json. Both runs used kernel wheel sources 2038e66e9c. No trace was collected in the second run. The one-device outputs and complete spans matched the native arm exactly again.
