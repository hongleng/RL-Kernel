# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import subprocess
import sys

import pytest
import torch

from rl_engine.ops.linear_attn import gdn_gated_rmsnorm
from rl_engine.ops.linear_attn._gdn_gated_rmsnorm import (
    CudaGatedRMSNorm,
    PyTorchGatedRMSNorm,
    RocmGatedRMSNorm,
)
from rl_engine.runtime.registry import kernel_registry


@pytest.fixture(params=["cpu", "cuda", "hip"])
def device(request):
    backend = request.param
    if backend == "cpu":
        return "cpu"
    if not torch.cuda.is_available() or bool(torch.version.hip) != (backend == "hip"):
        pytest.skip(f"{backend} device required")
    return "cuda"


def test_runtime_gated_rmsnorm_provider_matches_public_call(device):
    x = torch.ones((1, 1, 128), device=device, requires_grad=True)
    z = torch.zeros_like(x)
    weight = torch.full((128,), 2.0, device=device)
    op = kernel_registry.get_op("gdn_gated_rmsnorm", device=x.device)
    if device == "cpu":
        expected_provider = PyTorchGatedRMSNorm
    else:
        expected_provider = RocmGatedRMSNorm if torch.version.hip else CudaGatedRMSNorm
    assert type(op) is expected_provider
    y = op(x, z, weight, eps=3.0)
    (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
    torch.testing.assert_close(y, gdn_gated_rmsnorm(x, z, weight, eps=3.0))
    torch.testing.assert_close(dx, torch.full_like(x, 0.375))


def test_dweight_stays_finite(device):
    x = torch.full((1, 1, 128), 1e10, device=device)
    z = torch.zeros_like(x)
    weight = torch.ones(128, device=device, requires_grad=True)
    y = gdn_gated_rmsnorm(x, z, weight)
    (dw,) = torch.autograd.grad(y, weight, torch.full_like(x, 1e30))
    torch.testing.assert_close(dw, torch.full_like(weight, 5e29), rtol=1e-4, atol=0)


def test_dgate_stays_finite(device):
    x = torch.ones((1, 1, 128), device=device)
    z = torch.full_like(x, -20, requires_grad=True)
    weight = torch.full((128,), 1e20, device=device)
    dy = torch.full_like(x, 1e20)

    y = gdn_gated_rmsnorm(x, z, weight, eps=3.0)
    (dz,) = torch.autograd.grad(y, z, dy)
    z64 = z.detach().cpu().double().requires_grad_()
    y64 = 0.5 * weight.cpu().double() * torch.special.expit(z64)
    (expected,) = torch.autograd.grad(y64, z64, dy.cpu().double())
    torch.testing.assert_close(dz.cpu(), expected.float(), rtol=1e-4, atol=0)


@pytest.mark.parametrize("active_cols,upstream", [(1, 1e30), (64, 1e38)])
def test_dx_stays_finite(device, active_cols, upstream):
    x = torch.full((1, 1, 128), 1e10, device=device, requires_grad=True)
    z = torch.zeros_like(x)
    weight = torch.ones(128, device=device)
    dy = torch.zeros_like(x)
    dy[..., :active_cols] = upstream

    y = gdn_gated_rmsnorm(x, z, weight)
    (dx,) = torch.autograd.grad(y, x, dy)
    # For uniform x, the RMSNorm Jacobian removes the mean of the cotangent.
    # At this scale the epsilon correction is far below FP32 precision.
    dy64 = dy.cpu().double()
    expected = (0.5 * (dy64 - dy64.mean(dim=-1, keepdim=True)) / 1e10).float()
    torch.testing.assert_close(dx.cpu(), expected, rtol=1e-4, atol=0)


def test_dweight_left_folds_token_then_head(device):
    x = torch.ones((2, 2, 128), device=device)
    z = torch.zeros_like(x)
    weight = torch.ones(128, device=device, requires_grad=True)
    row_grad = torch.tensor([[2.0**27, -(2.0**27)], [4.0, 0.0]], device=device)
    y = gdn_gated_rmsnorm(x, z, weight, eps=3.0)
    (dw,) = torch.autograd.grad(y, weight, row_grad[..., None].expand_as(x))

    # Row contributions are dy / 4. Fold [large, -large, 1, 0] to 1.
    # Head-major traversal would lose the 1 before subtracting large.
    torch.testing.assert_close(dw, torch.ones_like(weight), atol=0, rtol=0)


def test_fp32_activations_keep_bf16_weight_gradient_store(device):
    x = torch.ones((1, 1, 128), dtype=torch.float32, device=device)
    weight = torch.ones(128, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = gdn_gated_rmsnorm(x, torch.zeros_like(x), weight, eps=3.0)
    (dw,) = torch.autograd.grad(y, weight, torch.full_like(x, 4.015625))

    # The exact gradient is 1.00390625, a BF16 midpoint that rounds to 1.
    assert dw.dtype == torch.bfloat16
    assert torch.equal(dw.view(torch.int16), torch.ones_like(weight).view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_signed_zero_weight_preserved_in_output_and_dz(device, dtype):
    x = torch.ones((1, 2, 128), dtype=dtype, device=device)
    x[:, 1].neg_()
    z = torch.zeros_like(x, requires_grad=True)
    weight = torch.zeros(128, dtype=dtype, device=device)
    weight[::2].neg_()

    y = gdn_gated_rmsnorm(x, z, weight)
    (dz,) = torch.autograd.grad(y, z, torch.ones_like(y))
    expected = x * weight
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(y.view(bits), expected.view(bits))
    assert torch.equal(dz.view(bits), expected.view(bits))


def test_dgate_stays_finite_with_small_weight(device):
    x = torch.zeros((1, 1, 128), device=device)
    x[..., 0] = 1.0
    z = torch.zeros_like(x, requires_grad=True)
    weight = torch.full((128,), 0.125, device=device)
    dy = torch.full_like(x, 3e38)

    y = gdn_gated_rmsnorm(x, z, weight)
    (dz,) = torch.autograd.grad(y, z, dy)
    expected = torch.zeros_like(x)
    # The first activation has RMS sqrt(1/128 + eps), and sigmoid'(0) = 1/4.
    expected[..., 0] = (float(dy[0, 0, 0]) * 0.125 / 4.0) / (1 / 128 + 1e-6) ** 0.5
    torch.testing.assert_close(dz, expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize(
    ("weight_value", "first_dy", "other_dy"),
    [(1e20, 1e20, 0.0), (2.0, 3e38, -3e38)],
    ids=["weighted_cotangent", "projection_subtraction"],
)
def test_dx_stays_finite_with_small_rstd(device, weight_value, first_dy, other_dy):
    x = torch.full((1, 1, 128), 1e10, device=device, requires_grad=True)
    z = torch.zeros_like(x)
    weight = torch.full((128,), weight_value, device=device)
    dy = torch.full_like(x, other_dy)
    dy[..., 0] = first_dy

    y = gdn_gated_rmsnorm(x, z, weight)
    (dx,) = torch.autograd.grad(y, x, dy)
    grad = dy.cpu().double() * weight.cpu().double() * 0.5
    expected = ((grad - grad.mean(dim=-1, keepdim=True)) / 1e10).float()
    torch.testing.assert_close(dx.cpu(), expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize(
    ("eps", "magnitude"),
    [(1e-6, 1e20), (1e-3, 1e20), (1e-6, 1e19)],
    ids=["default_eps", "custom_eps", "finite_cancellation"],
)
def test_dx_weighted_cotangent_overflow(device, eps, magnitude):
    _check_dx_weighted_cotangent_overflow(device, eps, magnitude)


def _check_dx_weighted_cotangent_overflow(device, eps, magnitude):
    x = torch.ones((1, 1, 128), device=device, dtype=torch.float32, requires_grad=True)
    z = torch.zeros_like(x)
    weight = torch.full((128,), magnitude, device=device, dtype=x.dtype)
    dy = torch.full_like(x, magnitude)

    y = gdn_gated_rmsnorm(x, z, weight, eps=eps)
    (dx,) = torch.autograd.grad(y, x, dy)

    x64 = x.detach().cpu().double().requires_grad_()
    rms64 = (x64.square().mean(dim=-1, keepdim=True) + eps).sqrt()
    y64 = (x64 / rms64) * weight.cpu().double() * 0.5
    (expected,) = torch.autograd.grad(y64, x64, dy.cpu().double())
    torch.testing.assert_close(dx.cpu(), expected.float(), rtol=1e-4, atol=0)

    packed = torch.cat((x.detach(), torch.zeros_like(x)), dim=0).requires_grad_()
    packed_out = gdn_gated_rmsnorm(packed, torch.zeros_like(packed), weight, eps=eps)
    packed_dy = torch.cat((dy, torch.ones_like(dy)), dim=0)
    (packed_dx,) = torch.autograd.grad(packed_out, packed, packed_dy)
    assert torch.equal(dx.view(torch.int32), packed_dx[:1].view(torch.int32))


@pytest.fixture(params=[torch.float32, torch.float16, torch.float64])
def set_default_dtype(request):
    original = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("simulate_legacy", [False, True], ids=["native", "legacy_ldexp"])
def test_dx_fp32_exponent_recovery(monkeypatch, simulate_legacy, set_default_dtype):
    if simulate_legacy:
        # Torch 2.4.1 forms the power before multiplying, using promotion from the exponent.
        monkeypatch.setattr(torch, "ldexp", lambda value, exponent: value * (2.0**exponent))
    _check_dx_weighted_cotangent_overflow("cpu", 1e-6, 1e20)

    x = torch.zeros((1, 1, 128), dtype=torch.float32, requires_grad=True)
    weight = torch.full((128,), 2.0**-100, dtype=x.dtype)
    dy = torch.full_like(x, 2.0**-47)
    # Values just below and above the midpoint between the first two subnormals.
    dy[..., :6] = torch.tensor(
        [
            0.0,
            -(2.0**-50),
            (1.5 - 2.0**-23) * 2.0**-48,
            -(2.0**-49),
            (1.5 + 2.0**-23) * 2.0**-48,
            2.0**-48,
        ],
        dtype=x.dtype,
    )
    (dx,) = torch.autograd.grad(gdn_gated_rmsnorm(x, x.detach(), weight, eps=1.0), x, dy)
    expected = (dy.double() * weight.double() * 0.5).float()
    assert torch.equal(dx.view(torch.int32), expected.view(torch.int32))

    weight.fill_(2.0**100)
    dy.fill_(2.0**30)
    dy[..., 1::2].neg_()
    # This lane stays finite and needs a power too small for FP16 during row scaling.
    dy[..., 0] = 1.0
    (dx,) = torch.autograd.grad(gdn_gated_rmsnorm(x, x.detach(), weight, eps=1.0), x, dy)
    expected = (dy.double() * weight.double() * 0.5).float()
    assert torch.equal(dx.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    ("logit", "weight_value", "upstream"),
    [(20, 1.0, 1e8), (20, 1e20, 1e-37), (105, 1e20, 1e23)],
    ids=["slope", "underflow", "extreme_logit"],
)
def test_dz_positive_saturation(device, logit, weight_value, upstream):
    x = torch.ones((1, 1, 128), device=device)
    z = torch.full_like(x, logit, requires_grad=True)
    weight = torch.full((128,), weight_value, device=device)
    dy = torch.full_like(x, upstream)

    y = gdn_gated_rmsnorm(x, z, weight, eps=3.0)
    (dz,) = torch.autograd.grad(y, z, dy)

    z64 = z.detach().cpu().double().requires_grad_()
    y64 = 0.5 * weight.cpu().double() * (1 - torch.special.expit(-z64))
    (expected,) = torch.autograd.grad(y64, z64, dy.cpu().double())
    torch.testing.assert_close(dz.cpu(), expected.float(), rtol=1e-4, atol=0)


def test_dx_weighted_gate_underflow(device):
    x = torch.zeros((1, 1, 128), device=device, requires_grad=True)
    z = torch.full_like(x, -58)
    weight = torch.full((128,), 1e-20, device=device)
    dy = torch.full_like(x, 3e38)

    y = gdn_gated_rmsnorm(x, z, weight)
    (dx,) = torch.autograd.grad(y, x, dy)

    x64 = x.detach().cpu().double().requires_grad_()
    rms64 = (x64.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
    y64 = (x64 / rms64) * weight.cpu().double() * torch.special.expit(z.cpu().double())
    (expected,) = torch.autograd.grad(y64, x64, dy.cpu().double())
    torch.testing.assert_close(dx.cpu(), expected.float(), rtol=1e-4, atol=0)


def test_rocm_gated_libdevice_import_failure_does_not_disable_plain_rmsnorm():
    pytest.importorskip("triton")
    script = """
import builtins
import triton.language
import pytest

original_import = builtins.__import__

def without_libdevice(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "triton.language.extra" and fromlist and "libdevice" in fromlist:
        raise ImportError("libdevice unavailable")
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = without_libdevice
from rl_engine.backends.shared.triton.norm.rmsnorm import RMSNormTritonOp

RMSNormTritonOp()
from rl_engine.backends.rocm.norm.gated_rmsnorm import gated_rmsnorm_forward

with pytest.raises(RuntimeError, match="Triton is not available"):
    gated_rmsnorm_forward(None, None, None, 1e-6)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize("fault", ["missing_cuda", "stale_cuda", "missing_hip_triton"])
def test_missing_device_provider_fails_explicitly(monkeypatch, fault):
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode

    from rl_engine.backends.cuda.norm import rmsnorm as native
    from rl_engine.backends.rocm.norm import gated_rmsnorm as rocm

    with FakeTensorMode():
        x = torch.empty((1, 1, 128), device="cuda")
        weight = torch.empty(128, device="cuda")
        is_hip = fault == "missing_hip_triton"
        monkeypatch.setattr(torch.version, "hip", "test" if is_hip else None)
        if is_hip:
            monkeypatch.setattr(rocm, "_TRITON_AVAILABLE", False)
            message = "Triton is not available"
        else:
            monkeypatch.setattr(native, "_EXT_AVAILABLE", fault == "stale_cuda")
            monkeypatch.setattr(native, "_C", SimpleNamespace(rmsnorm_gated_api_version=2))
            message = "gated RMSNorm ABI 3"
        with pytest.raises(RuntimeError, match=message):
            gdn_gated_rmsnorm(x, x, weight)


@pytest.mark.parametrize("op", ["gdn_gates", "gdn_qk_l2norm"])
def test_gdn_preprocessing_rejects_cpu_inputs(op):
    pytest.importorskip("triton")
    from rl_engine.ops import linear_attn

    x = torch.zeros(2, 32)
    param = torch.zeros(32)
    args = (x, x, param, param) if op == "gdn_gates" else (x,)
    with pytest.raises(ValueError, match="CUDA"):
        getattr(linear_attn, op)(*args)


@pytest.mark.parametrize("tokens", [0, 1, 63, 64, 65, 257])
@pytest.mark.parametrize("store_dtype", [torch.float32, torch.bfloat16])
def test_rocm_gated_fold_matches_explicit_fp32_reduction(tokens, store_dtype):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("ROCm hardware required")
    from rl_engine.backends.rocm.norm.gated_rmsnorm import gated_rmsnorm_reduce_dw

    rng = torch.Generator().manual_seed(923)
    # Transposition exercises separate row/column strides.
    rows = torch.randn(128, tokens * 32, generator=rng).cuda().T
    if tokens:
        rows[:, 0] = -0.0
        rows[:, 1] = 1
        rows[0, 1], rows[-1, 1] = 2.0**25, -(2.0**25)
        rows[:, 2] = 0.0
        rows[0, 2] = 1.00390625  # BF16 midpoint
        rows[:, 3] = 0.0
        rows[0, 3] = torch.finfo(torch.float32).tiny / 2
    expected = torch.zeros(128, device=rows.device, dtype=torch.float32)
    for row in rows:
        expected = expected + row
    actual = gated_rmsnorm_reduce_dw(rows, store_dtype)
    bits = torch.int32 if store_dtype == torch.float32 else torch.int16
    assert actual.dtype == store_dtype
    assert torch.equal(actual.view(bits), expected.to(store_dtype).view(bits))
