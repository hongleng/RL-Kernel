# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.backends.extension import _C


@pytest.fixture
def binding():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("native CUDA device required")
    assert getattr(_C, "rmsnorm_gated_api_version", None) == 3, "gated CUDA ABI 3 required"
    return _C


def test_empty_forward_and_backward(binding):
    x = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(128, device=x.device)
    y, rstd = binding.rmsnorm_gated_forward(x, weight, x, 1e-6)
    dx = binding.rmsnorm_gated_backward_dx(x, x, weight, x, rstd, 1e-6)
    assert y.shape == dx.shape == x.shape
    assert y.dtype == dx.dtype == x.dtype
    assert rstd.shape == (0,) and rstd.dtype == torch.float32


@pytest.mark.parametrize(
    ("tensor_name", "shape", "dtype", "message"),
    [
        ("dy", (1, 128), torch.float32, "dy must have the same shape"),
        ("dy", (2, 128), torch.bfloat16, "dy must have the same dtype"),
        ("rstd", (2, 1), torch.float32, r"rstd must be \[T\]"),
        ("rstd", (2,), torch.bfloat16, "rstd must be float32"),
    ],
)
def test_backward_rejects_invalid_tensor(binding, tensor_name, shape, dtype, message):
    x = torch.ones((2, 128), device="cuda")
    weight = torch.ones(128, device=x.device)
    args = {"dy": x, "rstd": torch.ones(2, device=x.device)}
    args[tensor_name] = torch.empty(shape, device=x.device, dtype=dtype)
    with pytest.raises(RuntimeError, match=message):
        binding.rmsnorm_gated_backward_dx(args["dy"], x, weight, x, args["rstd"], 1e-6)


@pytest.mark.parametrize(
    ("tensor_name", "shape", "dtype", "message"),
    [
        ("weight", (127,), torch.float32, r"weight must be \[128\]"),
        ("weight", (128,), torch.float16, "weight must be float32 or bfloat16"),
        ("gate", (2, 128), torch.bfloat16, "gate must have the same dtype"),
    ],
)
def test_forward_rejects_invalid_tensor(binding, tensor_name, shape, dtype, message):
    x = torch.ones((2, 128), device="cuda")
    args = {"weight": torch.ones(128, device=x.device), "gate": x}
    args[tensor_name] = torch.empty(shape, device=x.device, dtype=dtype)
    with pytest.raises(RuntimeError, match=message):
        binding.rmsnorm_gated_forward(x, args["weight"], args["gate"], 1e-6)
