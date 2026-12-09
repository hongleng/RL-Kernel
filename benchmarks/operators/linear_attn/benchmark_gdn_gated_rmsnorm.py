# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import argparse
from time import perf_counter

import torch

from rl_engine.ops.linear_attn import gdn_gated_rmsnorm


def main():
    parser = argparse.ArgumentParser(description="Time GDN gated RMSNorm forward and local VJP.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if min(args.tokens, args.heads, args.iterations) < 1 or args.warmup < 0:
        parser.error("tokens, heads and iterations must be positive and warmup nonnegative")

    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    generator = torch.Generator(device=device).manual_seed(923)
    shape = (args.tokens, args.heads, 128)
    x, z, weight = (
        torch.randn(s, device=device, dtype=dtype, generator=generator).requires_grad_()
        for s in (shape, shape, (128,))
    )
    dy = torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def step():
        y = gdn_gated_rmsnorm(x, z, weight)
        torch.autograd.grad(y, (x, z, weight), dy)

    for _ in range(args.warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(args.iterations):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = (perf_counter() - start) * 1000 / args.iterations
    platform = "hip" if device.type == "cuda" and torch.version.hip else device.type
    print(f"{platform} {args.dtype} {shape} forward+vjp: {ms:.3f} ms")


if __name__ == "__main__":
    main()
