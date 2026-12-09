# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent FP32 gold for Qwen4 sigmoid gated RMSNorm."""

from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable


@contextmanager
def _gold_precision(device_type):
    matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(matmul_precision)


class _GatedRMSNormGoldNormalize(torch.autograd.Function):
    """The FP32 normalization term of the registered gated RMSNorm gold."""

    @staticmethod
    def forward(ctx, x, eps):
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        rms = (norm.square() / x.size(-1) + eps).sqrt()
        ctx.save_for_backward(x, rms)
        ctx.eps = eps
        return x / rms

    @staticmethod
    def _fixed_mean_product(left, right):
        # H=128. Pair channels separated by half the remaining width at each step.
        partial = left * (right / left.size(-1))
        while partial.size(-1) > 1:
            lower, upper = partial.chunk(2, dim=-1)
            partial = lower + upper
        return partial

    @staticmethod
    def _projection_residual(gradient, x, coefficient):
        # Recover product rounding with two 12-bit significand parts. Some
        # PyTorch addcmul kernels round the product before the addition.
        x_hi = (x.view(torch.int32) & -4096).view(torch.float32)
        coefficient_hi = (coefficient.view(torch.int32) & -4096).view(torch.float32)
        x_lo = x - x_hi
        coefficient_lo = coefficient - coefficient_hi
        product = x * coefficient
        error = x_hi * coefficient_hi - product
        error = error + x_lo * coefficient_hi
        error = error + x_hi * coefficient_lo
        error = error + x_lo * coefficient_lo
        return (gradient - product) - error

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_normalized):
        x, rms = ctx.saved_tensors
        with _gold_precision(x.device.type):
            rstd = rms.reciprocal()
            normalized = x * rstd
            projection = _GatedRMSNormGoldNormalize._fixed_mean_product(grad_normalized, normalized)
            coefficient = projection * rstd
            # Project the residual to remove error in the estimated radial component.
            residual = _GatedRMSNormGoldNormalize._projection_residual(
                grad_normalized, x, coefficient
            )
            residual_projection = _GatedRMSNormGoldNormalize._fixed_mean_product(
                residual, normalized
            )
            tangent = residual - normalized * residual_projection
            # Keep the radial epsilon term even when it rounded out of the forward statistic.
            epsilon_fraction = (ctx.eps * rstd) * rstd
            radial = (x * coefficient) * epsilon_fraction
            return (tangent + radial) * rstd, None


class Qwen4GatedRMSNormGold:
    @staticmethod
    def forward_fp32(
        x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, *, eps: float
    ) -> torch.Tensor:
        with _gold_precision(x.device.type):
            normalized = _GatedRMSNormGoldNormalize.apply(x.float(), eps)
            return normalized * weight.float() * torch.special.expit(z.float())
