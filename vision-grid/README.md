# Ascend 950DT vision residual normalization

[Kernel](https://github.com/AkiYangDev/sgl-kernel-npu/commit/2a0497f62d8fe3d78e032355cc59d3574533771a) · [SGLang](https://github.com/AkiYangDev/sglang/commit/16ae35c60ef4579cd562b8c8d647f7927e053310) · [Per-rank timings](timings.csv)

DeepSeek-V4.1 1214, 266 vision tensors, CANN 9.3.0.P250, PyTorch 2.13.0 and Triton 3.6.0. Both arms use fused vision blocks and the same weights. The baseline disables only the preparation helper to retain the split FP32 mean. The candidate allows it to select a reduction before sharding. The two arms use separate graph caches. Each call encodes the input again. We checked each image embedding against its unsharded single-image reference with zero tolerances after timing.

The solo and rgbsingle suites use one device. The quad and rgbfour suites use four ranks with HCCL. The RGB suites use NPU resize. The others use CPU resize. Byte cases include Pillow decoding from memory. All cases end after device synchronization with the image embeddings assembled. The language model and server are outside this measurement.

Repeat ABBA then BAAB with eight warmups per arm. For each measured call take the largest local duration across ranks after a barrier, then the median across calls. Samples are numbered independently per arm. Each slash separates alternating inputs. The capacity column is the configured graph budget, which also permits eager execution. The last column gives the relative reduction in median latency.

| Suite | Case | Patch grids | Start | Capacity | Calls per arm | Split ms | Prepared ms | Reduction |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| solo | small | 34x46 | BF16 patches | 6 | 24 | 8.664 | 8.080 | 6.75% |
| solo | large | 78x110 / 78x110 | BF16 patches | 6 | 24 | 84.617 | 83.575 | 1.23% |
| solo | cat | 48x72 | BF16 patches | 6 | 20 | 20.306 | 19.408 | 4.42% |
| solo | eager | 34x46 | BF16 patches | 0 | 24 | 9.660 | 8.439 | 12.64% |
| solo | jpeg | 34x46 | bytes | 6 | 24 | 16.915 | 16.332 | 3.45% |
| solo | jpegLarge | 78x110 / 78x110 | bytes | 6 | 24 | 167.068 | 165.256 | 1.08% |
| solo | mixed | 48x72 + 51x72 + 78x110 / 51x72 + 48x72 + 78x110 | BF16 patches | 6 | 12 | 127.643 | 126.029 | 1.26% |
| solo | png | 80x72 | bytes | 6 | 12 | 73.157 | 73.130 | 0.04% |
| solo | pair | 48x72 + 51x72 / 51x72 + 48x72 | BF16 patches | 6 | 12 | 43.660 | 41.937 | 3.95% |
| quad | large | 78x110 / 78x110 | BF16 patches | 6 | 24 | 30.382 | 29.131 | 4.12% |
| quad | eager | 78x110 / 78x110 | BF16 patches | 0 | 20 | 32.192 | 30.842 | 4.19% |
| quad | mixed | 48x72 + 51x72 + 78x110 / 51x72 + 48x72 + 78x110 | BF16 patches | 6 | 16 | 50.419 | 48.450 | 3.91% |
| quad | pair | 48x72 + 51x72 / 51x72 + 48x72 | BF16 patches | 6 | 12 | 22.232 | 21.928 | 1.37% |
| quad | jpegLarge | 78x110 / 78x110 | bytes | 6 | 32 | 110.519 | 109.631 | 0.80% |
| rgbsingle | jpeg | 34x46 | bytes | 6 | 24 | 10.371 | 9.829 | 5.23% |
| rgbsingle | photo | 48x72 | bytes | 6 | 20 | 26.694 | 25.925 | 2.88% |
| rgbsingle | png | 80x72 | bytes | 6 | 16 | 48.051 | 48.081 | -0.06% |
| rgbsingle | jpegLarge | 78x110 / 78x110 | bytes | 6 | 24 | 95.702 | 93.974 | 1.81% |
| rgbfour | large | 78x110 / 78x110 | RGB plan | 6 | 24 | 31.137 | 30.186 | 3.05% |
| rgbfour | jpegLarge | 78x110 / 78x110 | bytes | 6 | 32 | 50.004 | 49.056 | 1.90% |
| rgbfour | mixed | 48x72 + 51x72 + 78x110 / 51x72 + 48x72 + 78x110 | bytes | 6 | 16 | 77.808 | 76.876 | 1.20% |
