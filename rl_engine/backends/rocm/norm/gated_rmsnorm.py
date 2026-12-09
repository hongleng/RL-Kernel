# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""ROCm Triton kernels for Qwen4 sigmoid gated RMSNorm."""

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    from rl_engine.backends.shared.triton.norm.rmsnorm import _rms_rstd

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

if _TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_gated_fwd_kernel(X, Z, W, Y, RSTD, H: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, H)
        offsets = row.to(tl.int64) * H + cols
        x = tl.load(X + offsets).to(tl.float32)
        z = tl.load(Z + offsets).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)
        rstd = _rms_rstd(x, H, EPS)

        tl.store(Y + offsets, (x * rstd) * w * tl.sigmoid(z))
        tl.store(RSTD + row, rstd)

    @triton.jit
    def _gated_frexp(value):
        # ROCm's ilogb lowers through FP64. A subnormal has value
        # significand * 2**-149, and that integer significand fits exactly in FP32.
        bits = value.to(tl.int32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        field = magnitude >> 23
        subnormal = magnitude.to(tl.float32).to(tl.int32, bitcast=True)
        normalized = tl.where(field == 0, subnormal, magnitude)
        exponent = (normalized >> 23) - 126 - tl.where(field == 0, 149, 0)
        fraction = normalized & 0x7FFFFF
        mantissa_bits = (bits & (-2147483648)) | (126 << 23) | fraction
        valid = (magnitude != 0) & (field != 255)
        return tl.where(valid, mantissa_bits.to(tl.float32, bitcast=True), value), tl.where(
            valid, exponent, 0
        )

    @triton.jit
    def _rmsnorm_gated_bwd_dx_kernel(DY, X, Z, W, RSTD, DX, H: tl.constexpr, EPS: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, H)
        offsets = row.to(tl.int64) * H + cols
        dy = tl.load(DY + offsets).to(tl.float32)
        x = tl.load(X + offsets).to(tl.float32)
        z = tl.load(Z + offsets).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)
        r = tl.load(RSTD + row)

        v = x * r
        sigmoid = tl.sigmoid(z)
        scale = (w * sigmoid) * tl.minimum(r, 1.0)
        grad = dy * scale
        output_scale = tl.maximum(r, 1.0)
        active = (dy != 0) & (w != 0) & (sigmoid != 0)
        tiny: tl.constexpr = 2.0**-126
        range_risk = (tl.abs(grad) * output_scale > 2.0**120) | (
            active & ((tl.abs(scale) < tiny) | (tl.abs(grad) < tiny))
        )
        scaled = tl.sum((range_risk & (r > 0) & (r < float("inf"))).to(tl.int32), axis=0) > 0
        output_exponent = 0
        if scaled:
            dy_m, dy_e = _gated_frexp(dy)
            w_m, w_e = _gated_frexp(w)
            g_m, g_e = _gated_frexp(sigmoid)
            exponent = tl.where(active, dy_e + w_e + g_e, -512)
            row_exponent = tl.max(exponent, axis=0)
            grad = libdevice.ldexp((dy_m * w_m) * g_m, exponent - row_exponent)
            output_scale, r_e = _gated_frexp(r)
            output_exponent = row_exponent + r_e

        p = tl.sum(grad * (v / H), axis=0)
        c = p * r
        b = tl.fma(-c, x, grad)
        q = tl.sum(b * (v / H), axis=0)
        tangent = tl.fma(-v, q, b)
        dx = tl.fma(x * c, (EPS * r) * r, tangent) * output_scale
        if scaled:
            dx = libdevice.ldexp(dx, output_exponent)
        tl.store(DX + offsets, dx)

    @triton.jit
    def _rmsnorm_gated_dw_fold(ROWS, DW, n_rows, stride_row, stride_col):
        cols = tl.program_id(0) * 64 + tl.arange(0, 64)
        total = tl.full((64,), 0.0, tl.float32)
        positions = ROWS + cols * stride_col
        # Keep one loop-carried FP32 accumulator per column in token/head order.
        for _ in range(n_rows):
            total = total + tl.load(positions)
            positions += stride_row
        tl.store(DW + cols, total)


def _require_triton():
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available for ROCm gated RMSNorm")


def gated_rmsnorm_forward(x, z, weight, eps):
    _require_triton()
    rows, hidden = x.shape
    y = torch.empty_like(x)
    rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        with torch.cuda.device(x.device):
            _rmsnorm_gated_fwd_kernel[(rows,)](
                x, z, weight, y, rstd, hidden, eps, num_warps=2, enable_fp_fusion=False
            )
    return y, rstd


def gated_rmsnorm_backward_dx(dy, x, z, weight, rstd, eps):
    _require_triton()
    rows, hidden = x.shape
    dx = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _rmsnorm_gated_bwd_dx_kernel[(rows,)](
            dy, x, z, weight, rstd, dx, hidden, eps, num_warps=2, enable_fp_fusion=False
        )
    return dx


def gated_rmsnorm_reduce_dw(rows, dtype):
    _require_triton()
    n_rows, hidden = rows.shape
    if not n_rows:
        return rows.new_zeros(hidden, dtype=dtype)
    dw = rows.new_empty(hidden, dtype=dtype)
    with torch.cuda.device(rows.device):
        _rmsnorm_gated_dw_fold[(hidden // 64,)](
            rows, dw, n_rows, *rows.stride(), num_warps=1, enable_fp_fusion=False
        )
    return dw
