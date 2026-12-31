# MegaGate and MegaMoE review checks on 950DT

[Unedited suite output](regression.log) · [Terminal replay of selected lines](regression.png)

The source overlays used the Python files and tests from the following Git trees with the installed kernel libraries. The separate DeepGEMM-Ascend package, PyTorch and torch_npu versions are in the first six lines of the log. Each process selected one device. The host had eight 28-core 950DT devices. EP8 used network layer 0.

| Source | Git tree printed by the runner | Result |
| --- | --- | --- |
| [#1403](https://github.com/AkiYangDev/sgl-kernel-npu/commit/54aea9a53b9a2166fea3aaa731b3d57b285b46be) | `d674f4f747fbd4bc836d008c845b4efaff4a1966` | 6 passed, inline example passed |
| [#1404](https://github.com/AkiYangDev/sgl-kernel-npu/commit/3d278789dcf07c217ed92e1e49e42fbc03833510) | `3a877b048aca6f63f0ece649b4bfc2078ea846f2` | EP1 and EP8 matched BF16 exactly, inline example passed |
| Both on [main](https://github.com/sgl-project/sgl-kernel-npu/commit/b2126e9ea55ecba1111f81b50986bcd8ea9e60ce) | `9b141a4ec0beb1ae165837b0627ffcb8f58dda84` | 5 default cases passed with explicit `deep_gemm`, 3 extra checks deselected |

The first failure is intentional. In a temporary copy of the Gate reference, replacing `row * 23333` with `row * 1` changed 12 of 42 IDs in `mixed-fixed-image-padding`. The runner captured the assertion and pytest summary, restored the original file, then ran the normal checks. The terminal screenshot shows a `findstr` query against the saved log.

## Reproduce the correctness checks

Run from the corresponding checkout with the matching NPU runtime and package libraries available. Use the Python blocks under Example in the two API pages for the inline checks. The tests use synthetic inputs. Timing and model evaluation are outside this run.

```bash
export DG_EP8_NETWORK_LAYER_INDEX=0
gate=tests/python/operators/moe/test_bf16_mega_gate.py
moe=tests/python/operators/moe/test_deepgemm_mega_moe.py
check() {
    python3 -m pytest -q -s --tb=short --disable-warnings --enable-perf=false "$@"
}
# Gate checkout
check "$gate" -m 'extra_checks or not extra_checks'
# MoE checkout
check "$moe" -m 'extra_checks or not extra_checks'
# Combined checkout
check "$gate" "$moe" --impl=deep_gemm
```

Log SHA256 `168a682a24a3a62003ec20b12c29f9b0073474fa06938d3fd92551206d327f51`
