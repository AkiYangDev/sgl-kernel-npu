import torch
import torch_npu
from sgl_kernel_npu.operators.multimodal import (
    add_residual_square,
    rmsnorm_from_mean_square,
)

x = torch.randn(32, 1024, device="npu", dtype=torch.bfloat16)
branch = torch.randn_like(x)
weight = torch.ones(1024, device=x.device, dtype=torch.float32)
squares = torch.empty_like(x, dtype=torch.float32)
residual, squares = add_residual_square(x, branch, out=(x, squares))
means = squares.mean(dim=-1, keepdim=True)  # one image
y = rmsnorm_from_mean_square(
    residual, means, weight, 1e-6, out=torch.empty_like(x)
)
assert residual is x and y.shape == x.shape and y.dtype == x.dtype
