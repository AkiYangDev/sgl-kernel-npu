# DeepSeek-V4.1-Flash-1214 on Ascend 910C

These measurements accompany [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) (`0ed4f256`) and [sgl-kernel-npu #1291](https://github.com/sgl-project/sgl-kernel-npu/pull/1291) (`dc838465`). The device ran CANN 9.3.0 B116. SGLang used PyTorch 2.15.0 with torch_npu 2.15.0.dev20261120. The vLLM 0.34.0 installation used vLLM Ascend 4d4b56587 and PyTorch 2.13.0 with torch_npu 2.13.0.post1. Only the packed multi-image method came from the newer vLLM Ascend snapshot 4977ea4673. See the SGLang PR for launch options.

## Recompute the tables

Run from this folder with Python 3.10 or later. Only the standard library is required.

```bash
python3 verify_profiles.py
python3 summarize.py
```

The verifier checks 54 windows and 80,628 compute kernels against [timelines.csv](timelines.csv). The second command regenerates [vision latency](vision.md), [first-token latency](times.md) and [image order](order.md). The service files are streams of JSON objects. Adjacent records in the concurrent run can share a line. The parser validates the 104 unique request keys on each side.

## Single-device vision latency

**Same device, same inputs.** One Ascend 910C logical device, CANN 9.3.0 B116, identical JPEG bytes and 266 vision tensors. P50 in ms over the last 24 of 32 calls per input, without profiling. Timing starts at in-memory bytes and ends after processing, vision encoding, alignment, span assembly and device synchronization. Each configuration ran in its own process with the same CPU quota, two OpenMP threads and no embedding reuse. The first two columns use the same SGLang revision with NPU preprocessing and graph capture disabled. The graph column enables a four-entry cache. The last column compares the two eager paths.

| JPEG input | Native blocks | Fused eager | Fusion + graph cache | vLLM Ascend eager | Eager reduction vs vLLM |
|---|---:|---:|---:|---:|---:|
| Cat | 38.83 | 23.32 | 23.33 | 32.60 | 28.5% |
| Dog | 38.94 | 23.31 | 23.43 | 32.25 | 27.7% |
| 896 × 672 | 54.96 | 42.99 | 42.87 | 47.66 | 9.8% |
| 2400 × 1700 | 248.69 | 216.87 | 217.88 | 258.37 | 16.1% |
| Cat + dog | 111.36 | 46.30 | 46.17 | 55.26 | 16.2% |
| Two large images | 367.47 | 323.89 | 316.58 | 379.54 | 14.7% |
| Three images | 496.52 | 415.39 | 412.95 | 485.96 | 14.5% |

The cat is 574 × 424 and the dog is 424 × 574. The pair uses 2400 × 1700 and 1050 × 1050. The triple uses 2400 × 1700, the dog and 1792 × 896. SGLang used its image processor and `get_image_feature`. vLLM used `ImageMediaIO` (four decode threads for multiple images), `DeepseekV4VLProcessor` and the packed `_process_image_input` method. See [service configuration](#ascend-910c-service) for runtime differences.

Fused and graph-enabled SGLang outputs matched the native SGLang embeddings bit for bit on all seven inputs. The two engines agreed on the lengths of all image spans. Cross-engine embeddings differed, with minimum cosine similarity 0.99923.

#### What the Ascend 910C profiles show

Three additional warmed iterations per case in eager mode, collected with torch_npu Level 1. Each cell is the median for **native SGLang / fused SGLang / vLLM Ascend**. The first column measures host time to prepare the image inputs. The device column covers all matched compute kernels in the entire call, including any device preprocessing. These columns can overlap. They must not be added.

| JPEG input | Preparation (ms) | Device compute (ms) | Compute kernels |
| --- | ---: | ---: | ---: |
| Cat | 1.95 / 2.19 / 7.05 | 31.20 / 21.57 / 20.53 | 1,532 / 540 / 706 |
| 896 × 672 | 2.75 / 3.02 / 5.57 | 52.79 / 39.58 / 40.36 | 1,498 / 506 / 706 |
| 2400 × 1700 | 11.28 / 11.66 / 59.74 | 236.48 / 204.99 / 194.57 | 1,936 / 560 / 706 |
| Cat + dog | 2.33 / 2.82 / 12.95 | 62.42 / 42.97 / 33.68 | 3,064 / 1,080 / 728 |
| Two large images | 11.65 / 11.88 / 68.05 | 354.16 / 303.04 / 297.68 | 3,816 / 1,064 / 728 |
| Three images | 12.29 / 13.04 / 75.16 | 468.46 / 398.19 / 399.61 | 5,350 / 1,606 / 750 |

- **Fusion within SGLang.** On the small cat image the cumulative gaps between compute intervals fell from 19.35 to 7.77 ms. On the large image attention still used 140.32 of the 204.99 ms of device compute.
- **Comparison with vLLM Ascend.** Image preparation accounts for much of the advantage. On three images the two engines had similar device compute time. vLLM packed the images into 32 attention launches, while SGLang issued 96. On the large single image vLLM used less device compute time.
- **Verification.** We joined all 80,628 compute kernels to host launches by connection ID in the SQLite exports, assigned each launch to one of 54 request markers and took the union of device intervals. This excludes transfers and avoids double-counting overlapping tasks. The vLLM text trace exporter warned about missing flow events. The database joins were complete.

The profiler issued a stop warning in continuous collection mode. All 18 expected outer markers and 36 inner markers were present per arm. The extracts omit machine metadata. The rows retain relative timings in nanoseconds. Each arm has its own origin at its first marker. Independent medians can differ from the median of a sum.

| File | Contents |
| --- | --- |
| `compute.csv.gz` | Kernel launches, device intervals, streams and names from the joined CANN_API, TASK, COMPUTE_TASK_INFO and STRING_IDS tables |
| `windows.csv` | Synchronized PYTORCH_API windows by arm, input and repetition, with host preparation and encoder intervals |
| `timelines.csv` | Three-sample medians. Gap counts time between the first and last compute interval without a compute kernel. It can include transfers. |
| `base.json`, `fused.json`, `graph.json`, `vl.json` | Native SGLang, fused SGLang, graph-enabled SGLang and vLLM Ascend. Each time sample gives preparation, encoding through synchronization and total ms. |
| `kernel.csv`, `native.csv` | Isolated operator tests in both directions, five warmups and five active iterations. Profiling directory and device identifiers removed. |

## Full service

One node, 16 logical devices, W4A8, attention DP4 × TP4 and EP16. Both services ran eager language models with thinking and speculative decoding disabled. SGLang enabled vision fusion and a four-entry graph cache. CPU placement and software versions differed. The vLLM service skipped automatic CPU pinning. Refer to the PR for details.

### Full-model first-token latency on Ascend 910C

Wall time in ms from the local streaming HTTP call to the first nonempty content token. Each serial case has 12 requests on DP rank 0. The final row has four synchronized batches of eight requests, with two requests targeting each DP rank. We include the first batch and use nearest-rank P95, which is the maximum for 12 samples. The timed runs use the original cat and dog photographs (1000 × 667 and 1000 × 714) for the unscaled inputs. The standalone vision test above resizes those two inputs.

| Input | Prompt tokens (SG / vLLM) | SGLang P50 | vLLM Ascend P50 | SGLang P95 | vLLM Ascend P95 |
|---|---:|---:|---:|---:|---:|
| Text control | 31 / 31 | 302.0 | 348.3 | 767.1 | 356.7 |
| Cat | 434 / 434 | 354.8 | 385.7 | 470.4 | 409.8 |
| 896 × 672 | 402 / 402 | 332.5 | 374.9 | 442.0 | 382.5 |
| 2400 × 1700 | 1022 / 1022 | 417.0 | 533.2 | 628.7 | 581.7 |
| Two large images | 1675 / 1675 | 531.4 | 718.2 | 564.6 | 898.9 |
| Three images | 2421 / 2421 | 697.6 | 1108.0 | 715.7 | 1137.7 |
| Three images, concurrency 8 | 2421 / 2421 | 2371.6 | 3286.8 | 7266.1 | 4916.0 |

The 104 message hashes, prompt lengths and single output tokens matched across engines. All requests completed. Each request has a distinct JPEG comment where applicable. SGLang flushed caches between serial calls and before each batch. vLLM disabled prefix caching. Both disabled the processor cache. No response reported a positive cached-token count.

**Tail latency.** SGLang had a higher P95 at concurrency eight. The eight slowest SGLang requests were all in the first batch (6.24–7.27 s). The last three batches had a combined P50 of 2.34 s for SGLang and 2.64 s for vLLM. Four bursts cannot establish a steady-state tail. These timings include the language model, scheduling and different Engram placements (SGLang device, vLLM shared CPU). They do not isolate the effect of this PR or measure decode throughput with DSpark.

### Three-image order

Each engine received all 27 triples per width from three solid colors and all eight triples from two photos. Inputs were identical across engines. Greedy generation used at most 32 output tokens. `*.order` contains the model answers and `*.tt` contains the streaming samples.

| Three-image sequence | SGLang | vLLM Ascend | Both wrong |
|---|---:|---:|---:|
| 574 × 424, solid colors | 20/27 | 20/27 | 7 |
| 573 × 424, solid colors | 27/27 | 27/27 | 0 |
| Cat and dog photographs | 8/8 | 8/8 | 0 |
