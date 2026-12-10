#!/usr/bin/env python3
"""Capture real QW4-12 launches and their Triton specializations."""

import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from rl_engine.backends.shared.triton.model_specific.qwen4 import hc as triton_hc
from rl_engine.models.qwen4 import hc


def review_ttgir(text, variant):
    """Find SSA dependencies for review. Other IR forms still need manual signoff."""
    operations = re.findall(r"^\s*(%\w+) = ([\w.]+) ([^\n]+)", text, re.MULTILINE)
    fmas = {result for result, op, _ in operations if op == "math.fma"}
    rounded = {
        result
        for result, op, args in operations
        if op == "arith.truncf"
        and args.split()[0] in fmas
        and re.search(r"xf32.*\bto\b.*xbf16", args)
    }
    widened = {
        result
        for result, op, args in operations
        if op == "arith.extf"
        and args.split()[0] in rounded
        and re.search(r"xbf16.*\bto\b.*xf32", args)
    }
    square = {
        result
        for result, op, args in operations
        if op == "arith.mulf" and any(args.startswith(f"{value}, {value} :") for value in widened)
    }
    reduce_operands = re.findall(r'"tt.reduce"\((%\w+)\)', text)
    return {
        "variant": variant,
        "fma_values": sorted(fmas),
        "bf16_from_fma": sorted(rounded),
        "fp32_from_bf16": sorted(widened),
        "square_of_widened": sorted(square),
        "reduction_uses_rounded_square": bool(square.intersection(reduce_operands)),
        "layouts": [
            line for line in text.splitlines() if line.startswith("#ttg") or " = #ttg." in line
        ],
    }


def main(out):
    kernels = {
        "_hc_update_kernel": "update",
        "_hc_combine_norm_kernel": "combine_norm",
        "_hc_sum_hidden_kernel": "sum_hidden",
    }
    launches = []
    compiled_variants = {}
    folds = []
    start_fold = hc.reduce_rows_fp32

    def fold(rows):
        label = f"qw4_fold_{len(folds)}"
        folds.append((label, list(rows.shape)))
        with record_function(label):
            return start_fold(rows)

    def record_launch(launch, kind):
        def run(*args, **kwargs):
            variant = kind
            if kind == "combine_norm":
                hidden, eps, inject = args[-3:]
                constexprs = {"H": hidden, "EPS": eps, "INJECT": inject}
                variant = "injected_norm" if inject else "norm_only"
                variant += "_" + str(args[3].dtype).split(".")[-1]
            elif kind == "sum_hidden":
                hidden, mean = args[-2:]
                constexprs = {"H": hidden, "MEAN": mean}
                variant += "_mean" if mean else "_sum"
            else:
                constexprs = {"H": args[-1]}
            with record_function(f"qw4_{variant}"):
                compiled = launch(*args, **kwargs)
            launches.append((variant, compiled.hash))
            compiled_variants[variant, compiled.hash] = compiled, constexprs
            return compiled

        return run

    # Compile once outside the trace, then capture all three forward paths and joint backward.
    residual = torch.full((4, 4, 2048), 0.5, device="cuda", dtype=torch.bfloat16).requires_grad_()
    pending = torch.full((4, 2048), 0.25, device="cuda", dtype=torch.bfloat16).requires_grad_()
    alpha = torch.ones((4, 4), device="cuda", dtype=torch.float32).requires_grad_()
    weights = tuple(
        torch.full((4, 2048), 0.1276041865348816, device="cuda", dtype=dtype).requires_grad_()
        for dtype in (torch.float32, torch.bfloat16)
    )
    contribution = torch.tensor([2**27, 1, -(2**27), 1], device="cuda", dtype=torch.bfloat16)
    cout = contribution[:, None, None].expand_as(residual).contiguous()
    zero = torch.zeros_like(residual)
    rounded = torch.full_like(residual, 0.75)

    def execute():
        gradients = []
        for weight in weights:
            for provider in ("unfused", "fused"):
                with record_function(f"qw4_forward_{provider}_{weight.dtype}"):
                    updated, norm = hc.hc_combine_norm(
                        residual, pending, alpha, weight, eps=0.4375, provider=provider
                    )
                with record_function(f"qw4_backward_{provider}_{weight.dtype}"):
                    grads = torch.autograd.grad(
                        (updated, norm), (residual, pending, alpha, weight), (zero, cout)
                    )
                gradients.append(grads[-1])
            with record_function(f"qw4_forward_norm_only_{weight.dtype}"):
                hc.hc_combine_norm(rounded, None, None, weight, eps=0.4375, provider="fused")
        torch.cuda.synchronize()
        return gradients

    execute()
    with ExitStack() as stack:
        stack.enter_context(patch.object(hc, "reduce_rows_fp32", fold))
        for name, kind in kernels.items():
            kernel = getattr(triton_hc, name)
            stack.enter_context(patch.object(kernel, "run", record_launch(kernel.run, kind)))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            gradients = execute()

    profiler.export_chrome_trace(str(out / "provider-trace.json"))
    # Correct ordering preserves the final 0.75 for all columns of dw.
    for gradient in gradients:
        assert torch.equal(gradient, torch.full_like(gradient, 0.75)), "ordered dw witness"

    events = profiler.events()
    device_names = [event.name for event in events if event.device_type.name in {"CUDA", "HIP"}]
    expected_counts = {
        "_hc_update_kernel": 2,
        "_hc_combine_norm_kernel": 6,
        "_hc_sum_hidden_kernel": 12,
    }
    for name, count in expected_counts.items():
        matches = sum(name in event for event in device_names)
        assert matches == count, (name, matches, count)

    expected_launches = []
    hidden_reductions = ["sum_hidden_mean", "sum_hidden_mean", "sum_hidden_sum"]
    for dtype in ("float32", "bfloat16"):
        expected_launches += ["update", f"norm_only_{dtype}"] + hidden_reductions
        expected_launches += [f"injected_norm_{dtype}"] + hidden_reductions + [f"norm_only_{dtype}"]
    assert [variant for variant, _ in launches] == expected_launches

    assert [shape for _, shape in folds] == [[4, 4, 2048], [4, 4, 2048]] * 4, folds
    native_kernels = sum("reduce_rows_fp32_left_fold_kernel" in name for name in device_names)
    fold_scopes = {
        event.name: [child for child in event.cpu_children if child.name == "aten::add"]
        for event in events
        if event.device_type.name == "CPU" and event.name.startswith("qw4_fold_")
    }
    fold_adds = {label: len(adds) for label, adds in fold_scopes.items()}
    add_device_kernels = {
        label: sum(bool(add.kernels) for add in adds) for label, adds in fold_scopes.items()
    }
    if torch.version.hip is None:
        assert native_kernels == len(folds), native_kernels
        assert fold_adds == dict.fromkeys((label for label, _ in folds), 0), fold_adds
    else:
        assert native_kernels == 0, native_kernels
        assert fold_adds == dict.fromkeys((label for label, _ in folds), 4), fold_adds
        assert add_device_kernels == fold_adds, "missing device adds under ordered folds"

    summaries = []
    suffix = "ptx" if torch.version.hip is None else "amdgcn"
    for (variant, digest), (kernel, constexprs) in compiled_variants.items():
        directory = out / "lowering" / variant / digest
        directory.mkdir(parents=True)
        for stage in ("ttgir", "llir", suffix):
            (directory / f"{kernel.name}.{stage}").write_text(kernel.asm[stage])
        metadata = kernel.metadata._asdict() | {"constexprs": constexprs}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        summaries.append(review_ttgir(kernel.asm["ttgir"], variant) | {"hash": digest})

    (out / "trace-summary.json").write_text(
        json.dumps(
            {
                "launch_variants": launches,
                "device_kernel_counts": expected_counts,
                "native_fold_device_kernels": native_kernels,
                "fold_shapes": folds,
                "pytorch_adds_per_fold": fold_adds,
                "device_add_kernels_linked_to_folds": add_device_kernels,
                "ttgir_review_hints": summaries,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
