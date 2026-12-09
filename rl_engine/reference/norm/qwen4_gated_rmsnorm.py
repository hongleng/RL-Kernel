# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU provider for Qwen4 sigmoid gated RMSNorm."""

import torch

from rl_engine.reference.norm.rms_norm import shape_invariant_rstd


def gated_rmsnorm_forward(x, z, weight, eps):
    """Return the final-cast output and FP32 per-row reciprocal RMS."""
    x32 = x.float()
    rstd = shape_invariant_rstd(x32, eps) if x.numel() else x32.new_empty((0,))
    y = x32 * rstd.unsqueeze(-1) * weight.float() * torch.sigmoid(z.float())
    return y.to(x.dtype), rstd


def _mean_product(left, right):
    partial = left * (right / left.size(-1))
    while partial.size(-1) > 1:
        lower, upper = partial.chunk(2, dim=-1)
        partial = lower + upper
    return partial


def _projection_residual(grad, x, coefficient):
    # ATen addcmul may round the product on CPUs without FMA. Split the
    # FP32 significands to recover that rounding in the sensitive subtraction.
    x_hi = (x.view(torch.int32) & -4096).view(torch.float32)
    c_hi = (coefficient.view(torch.int32) & -4096).view(torch.float32)
    x_lo, c_lo = x - x_hi, coefficient - c_hi
    product = x * coefficient
    error = ((x_hi * c_hi - product) + x_lo * c_hi) + x_hi * c_lo
    return (grad - product) - (error + x_lo * c_lo)


def _ldexp_fp32(value, exponent):
    # Torch 2.4.1 forms the power using the default dtype for integer exponents.
    return torch.ldexp(value, exponent.float())


def _restore_fp32_exponent(value, exponent):
    mantissa, value_exponent = torch.frexp(value)
    total = (value_exponent + exponent).clamp(-150, 129)
    final = total.clamp(-126, 127)
    # Both powers fit as normal FP32 values, even when ldexp uses multiply
    # by a power. The first product is exact and only the last can round.
    return _ldexp_fp32(_ldexp_fp32(mantissa, total - final), final)


def gated_rmsnorm_backward_dx(dy, x, z, weight, rstd, eps):
    x32, dy32, w32 = x.float(), dy.float(), weight.float()
    r = rstd.unsqueeze(-1)
    v = x32 * r
    sigmoid = torch.sigmoid(z.float())
    scale = (w32 * sigmoid) * r.clamp(max=1.0)
    grad = dy32 * scale
    output_scale = r.clamp(min=1.0)
    active = (dy32 != 0) & (w32 != 0) & (sigmoid != 0)
    tiny = torch.finfo(torch.float32).tiny
    # Leave headroom for the projection coefficient and avoid using a rounded-out product.
    range_risk = (grad.abs() * output_scale > 2.0**120) | (
        active & ((scale.abs() < tiny) | (grad.abs() < tiny))
    )
    scaled = (range_risk & (r > 0) & r.isfinite()).any(dim=-1)
    has_scaled_rows = bool(scaled.any())
    if has_scaled_rows:
        # Carry a common binary exponent outside the row VJP. Accumulate
        # mantissas so that neither w*sigmoid nor the weighted dy needs to fit.
        dy_m, dy_e = torch.frexp(dy32[scaled])
        w_m, w_e = torch.frexp(w32)
        g_m, g_e = torch.frexp(sigmoid[scaled])
        exponent = dy_e + w_e + g_e
        exponent = torch.where(active[scaled], exponent, -512)
        row_exponent = exponent.amax(dim=-1, keepdim=True)
        grad[scaled] = _ldexp_fp32((dy_m * w_m) * g_m, exponent - row_exponent)
        r_m, r_e = torch.frexp(r[scaled])
        output_scale[scaled] = r_m

    c = _mean_product(grad, v) * r
    b = _projection_residual(grad, x32, c)
    q = _mean_product(b, v)
    tangent = b - v * q
    radial = (x32 * c) * ((eps * r) * r)
    dx = (tangent + radial) * output_scale
    if has_scaled_rows:
        dx[scaled] = _restore_fp32_exponent(dx[scaled], row_exponent + r_e)
    return dx.to(x.dtype)
