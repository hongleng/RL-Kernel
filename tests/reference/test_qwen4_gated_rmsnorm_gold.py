# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import torch

from rl_engine.reference.norm.qwen4_gated_rmsnorm_gold import Qwen4GatedRMSNormGold


def test_gated_rmsnorm_fp32_gold_preserves_nonuniform_radial_gradient():
    row = torch.tensor([-2.0, 1.0, 3.0, -4.0]).repeat(32) / 32
    x = row.expand(1, 32, 128).requires_grad_()

    y = Qwen4GatedRMSNormGold.forward_fp32(x, torch.zeros_like(x), torch.ones_like(row), eps=1e-6)
    (dx,) = torch.autograd.grad(y, x, 16384.0 * x.detach())

    # Decimal coefficient for a proportional cotangent: 8192 * eps / rms**3.
    expected = (x.detach().double() * 13.066493178447545844).float()
    torch.testing.assert_close(dx, expected, atol=1e-6, rtol=0)


def test_gated_gold_scopes_precision_under_ambient_autocast(monkeypatch):
    from rl_engine.reference.norm import qwen4_gated_rmsnorm_gold as gold

    def run():
        x = torch.linspace(-1, 1, 128).reshape(1, 1, 128).requires_grad_()
        z = torch.zeros_like(x, requires_grad=True)
        w = torch.ones(128, requires_grad=True)
        y = Qwen4GatedRMSNormGold.forward_fp32(x, z, w, eps=1e-6)
        return y, *torch.autograd.grad(y, (x, z, w), torch.ones_like(y))

    expected = run()
    vector_norm = torch.linalg.vector_norm
    residual = gold._GatedRMSNormGoldNormalize._projection_residual
    guarded = []

    def check(fn):
        def wrapped(*args, **kwargs):
            assert not torch.is_autocast_enabled("cpu")
            assert torch.get_float32_matmul_precision() == "highest"
            guarded.append(fn)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(torch.linalg, "vector_norm", check(vector_norm))
    monkeypatch.setattr(
        gold._GatedRMSNormGoldNormalize, "_projection_residual", staticmethod(check(residual))
    )
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = run()
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(precision)
    assert guarded == [vector_norm, residual]
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
