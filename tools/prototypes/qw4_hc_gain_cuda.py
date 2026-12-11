"""Probe the #946 inline gain expression without modifying the forward schedule."""

import torch
import triton
import triton.language as tl

from rl_engine.backends.cuda.mhc.qwen4_hc import _injection_gain


@triton.jit
def _materialize_gain(logits, alpha, N: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    z = tl.load(logits + i, i < N, other=0).to(tl.float32)
    tl.store(alpha + i, _injection_gain(z, 4), i < N)


def inline_gain(logits):
    out = torch.empty_like(logits, dtype=torch.float32)
    _materialize_gain[(triton.cdiv(logits.numel(), 128),)](logits, out, logits.numel(), 128)
    return out
