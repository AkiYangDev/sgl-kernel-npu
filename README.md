**Linux · Ascend 950 · Python 3.12 · PyTorch `2.13.0+cpu` · torch-npu `2.13.0.post1` · CANN `9.3.0.P250`**

这是 [sgl-kernel-npu #1283](https://github.com/sgl-project/sgl-kernel-npu/pull/1283) 的独立 DeepGEMM 预览包，供镜像集成和算子验证使用。按容器内 `uname -m` 选择一个 wheel。安装后使用 `import deep_gemm`。包中包含 MegaMoE、MegaMHC 和 JIT 头文件。使用 #1283 新增的两个 Python 接口还需要安装对应的 `sgl-kernel-npu`。

| CPU 架构 | 下载 | 已验证 |
| --- | --- | --- |
| aarch64 / ARM64 | [ARM64 wheel](https://github.com/AkiYangDev/sgl-kernel-npu/releases/download/deepgemm-1283-a86a44c-torch213/sgl_deepgemm_ascend-0.1.6%2Bsgl.a86a44ca72e2-cp312-cp312-linux_aarch64.whl) | 原生编译，安装、导入、接口检查和 7 组 MegaMoE 离线编译通过 |
| x86_64 / AMD64 | [x86_64 wheel](https://github.com/AkiYangDev/sgl-kernel-npu/releases/download/deepgemm-1283-a86a44c-torch213/sgl_deepgemm_ascend-0.1.6%2Bsgl.a86a44ca72e2-cp312-cp312-linux_x86_64.whl) | GCC 13 交叉编译，使用 P250 x86_64 库，在 QEMU 中导入完整扩展并检查接口通过。需要 glibc ≥ 2.34 和提供 `GLIBCXX_3.4.31` 的 libstdc++ |

### 在镜像里安装

先加载 CANN 环境，确认上表的 PyTorch 和 torch-npu 已安装。请在没有其他包提供 `deep_gemm` 的环境中执行。首次运行算子需要 CANN 编译工具和开发头文件。

```bash
set -e
base=https://github.com/AkiYangDev/sgl-kernel-npu/releases/download/deepgemm-1283-a86a44c-torch213
wheel="sgl_deepgemm_ascend-0.1.6+sgl.a86a44ca72e2-cp312-cp312-linux_$(uname -m).whl"
curl -fL "$base/${wheel/+/%2B}" -o "$wheel"
curl -fL "$base/SHA256SUMS" -o SHA256SUMS
grep -F "  $wheel" SHA256SUMS | sha256sum -c -
python3 -m pip install --no-deps --force-reinstall "./$wheel"
python3 - <<'PY'
import inspect, platform, torch, torch_npu, deep_gemm as dg
print(platform.machine(), torch.__version__, torch_npu.__version__)
print(dg.__version__, dg.__file__)
assert dg.__version__ == "0.1.6+sgl.a86a44ca72e2"
for name in ("shared_routed_post_scale", "num_ai_cores"):
    assert name in inspect.signature(dg.fp8_fp4_mega_moe).parameters
    assert name in dg._C.fp8_fp4_mega_moe.__doc__
print("DeepGEMM import and bindings OK")
PY
```

看到 `DeepGEMM import and bindings OK` 表示当前 Python 已加载对应的扩展。两份预览包尚未执行 NPU 真机推理。#1283 的发布流水线另配 PyTorch 2.15，请按构建环境区分同名文件。

### 源码和版本

- 算子来自 [baimangmang3/DeepGEMM-Ascend-public @ a86a44ca72e266bc5b4ad2605da2b48f22d038b8](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/a86a44ca72e266bc5b4ad2605da2b48f22d038b8)，包含 [#65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65)。
- [#1283 构建脚本 @ 2e664decc3e50b1cdccb6f0ea306e64f848ab762](https://github.com/sgl-project/sgl-kernel-npu/blob/2e664decc3e50b1cdccb6f0ea306e64f848ab762/.github/scripts/build_deepgemm.py) 在临时头文件中将 DeepJIT 的 ARM 专用路径改为 CANN 的 `asc/include/adv_api`。x86_64 复用同一份源码选择和头文件处理逻辑，交叉编译后使用 `wheel pack` 打包。
- 固定依赖为 [DeepJIT @ 18fe520](https://github.com/deepseek-ai/DeepJIT/tree/18fe520b0473fc45d32d2f0e86923da707de19ab) 和 [magic_enum @ b233b96](https://github.com/Neargye/magic_enum/tree/b233b96e49d371bad00300f59b5ba581100b8745)。两个 wheel 都附带三份许可证。
- [SHA256SUMS](https://github.com/AkiYangDev/sgl-kernel-npu/releases/download/deepgemm-1283-a86a44c-torch213/SHA256SUMS) 用于核对下载内容。页面下方自动生成的 Source code 归档只包含构建脚本、许可证和本说明，安装请选上表的 `.whl`。

