"""QW4-15 target-only evidence adapters for the frozen public operator and test nodes."""

import argparse
from contextlib import contextmanager
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from common import load, require, save, trace_kernels
from matrix import BIND, MODEL, PRE
from review import FOLD_RANGES, profiled_folds
import torch

GATED_NAMES = ("rmsnorm_gated_fwd_kernel", "rmsnorm_gated_bwd_dx_kernel")
FOLD = {"sm90": "reduce_rows_fp32_left_fold", "gfx950": "_rmsnorm_gated_dw_fold"}
GATES_NAMES = ("_gdn_gates_kernel", "_gdn_l2norm_kernel")
EMPTY_PRE = f"{PRE}::test_empty_tokens_have_empty_outputs_and_zero_parameter_vjp"


def empty_gate_folds(node, target, trace, selected):
    if not selected:
        return []
    require(
        target == "sm90" and node == EMPTY_PRE and len(selected) == 2,
        f"{node}: empty target launched kernels",
    )
    events = load(trace)["traceEvents"]
    for kernel in selected:
        args = kernel["args"]
        external_id = args.get("External id")
        correlation = args.get("correlation")
        require(
            FOLD[target] in kernel["name"]
            and external_id is not None
            and correlation is not None
            and args.get("stream") is not None,
            f"{node}: unexpected or unattributed empty kernel {kernel['name']}",
        )
        scopes = [
            e
            for e in events
            if e.get("cat") == "cpu_op"
            and e.get("name") == "GDNDecayBetaBackward"
            and e.get("args", {}).get("External id") == external_id
        ]
        launches = [
            e
            for e in events
            if e.get("cat") in ("cuda_runtime", "cuda_driver")
            and e.get("args", {}).get("correlation") == correlation
            and e.get("args", {}).get("External id") == external_id
        ]
        require(
            len(scopes) == len(launches) == 1
            and scopes[0]["tid"] == launches[0]["tid"]
            and scopes[0]["ts"] <= launches[0]["ts"] < scopes[0]["ts"] + scopes[0]["dur"],
            f"{node}: empty fold is not attributable to Gates parameter VJP",
        )
    require(
        len({k["args"]["correlation"] for k in selected}) == len(selected),
        f"{node}: duplicate fold correlations",
    )
    return [
        {
            "name": k["name"],
            "stream": k["args"]["stream"],
            "correlation": k["args"]["correlation"],
            "external_id": k["args"]["External id"],
            "duration_us": k["dur"],
        }
        for k in selected
    ]


def operations(tokens, dtype_name, device):
    from rl_engine.ops.linear_attn import gdn_gated_rmsnorm

    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    generator = torch.Generator(device=device).manual_seed(923)
    shape = (tokens, 32, 128)
    x, z, weight = (
        torch.randn(s, device=device, dtype=dtype, generator=generator).requires_grad_()
        for s in (shape, shape, (128,))
    )
    dy = torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def step():
        y = gdn_gated_rmsnorm(x, z, weight)
        torch.autograd.grad(y, (x, z, weight), dy)

    return step


def benchmark(out, dtype, tokens, cpu):
    device = "cpu" if cpu else "cuda"
    warmup, count = (1, 1) if cpu else (5, 20)
    step = operations(tokens, dtype, device)

    def sync():
        if not cpu:
            torch.cuda.synchronize()

    for _ in range(warmup):
        step()
    sync()
    start = perf_counter()
    for _ in range(count):
        step()
    sync()
    wall = perf_counter() - start
    peak = baseline = None
    if not cpu:
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        sync()
        peak = torch.cuda.max_memory_allocated()
    save(
        out,
        {
            "dtype": dtype,
            "tokens": tokens,
            "heads": 32,
            "hidden": 128,
            "device": device,
            "warmup": warmup,
            "iterations": count,
            "wall_seconds": wall,
            "ms_per_vjp": 1000 * wall / count,
            "tokens_per_second": tokens * count / wall,
            "peak_allocated_bytes": peak,
            "baseline_allocated_bytes": baseline,
        },
    )


def capture(out, target, mode):
    import pytest

    device = "cuda" if target == "sm90" else "hip"
    if mode == "empty":
        nodes = [
            f"{MODEL}::test_empty_output_and_gradients[{device}]",
            EMPTY_PRE,
        ]
        if target == "sm90":
            nodes.append(f"{BIND}::test_empty_forward_and_backward")
    else:
        nodes = [
            f"{MODEL}::test_device_row_invariance_and_current_stream[{device}]",
            f"{PRE}::test_gates_and_qk_use_operand_device_and_selected_stream[current]",
            *(
                f"{PRE}::test_{op}_and_local_vjp_match_cpu_golden[dtype{index}]"
                for op in ("v32_gates", "qk16_d128_norm")
                for index in (0, 1)
            ),
        ]

    # One trace per node keeps the selected-stream evidence separate from initialization.
    class Capture:
        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item):
            index = nodes.index(item.nodeid)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profile:
                with torch.profiler.record_function(item.nodeid):
                    yield
                torch.cuda.synchronize()
            profile.export_chrome_trace(str(out / f"{mode}-{index}.json"))

    require(
        pytest.main(["-q", "-x", "-p", "no:cacheprovider", *nodes], plugins=[Capture()]) == 0,
        f"{mode} trace pytest failed",
    )
    evidence = []
    for index, node in enumerate(nodes):
        trace = out / f"{mode}-{index}.json"
        kernels = trace_kernels(trace)
        names = (*GATED_NAMES, FOLD[target], *GATES_NAMES)
        matched = [k for k in kernels if any(name in k["name"] for name in names)]
        selected = [
            (k["name"], k["args"].get("stream"), k["args"].get("correlation"), k["dur"])
            for k in matched
        ]
        record = {"node": node, "trace": trace.name, "kernels": selected}
        if mode == "empty":
            record["gates_parameter_vjp_folds"] = empty_gate_folds(node, target, trace, matched)
            record["kernels"] = []
        else:
            if index == 0:
                expected = (*GATED_NAMES, FOLD[target])
            elif index == 1:
                expected = GATES_NAMES
            else:
                expected = (GATES_NAMES[0 if index in (2, 3) else 1],)
            require(
                all(any(name in e[0] for e in selected) for name in expected)
                and all(e[1] is not None and e[2] is not None for e in selected),
                f"{node}: missing actual kernels, stream or correlation",
            )
            if index == 0:
                streams_per_kernel = [{e[1] for e in selected if name in e[0]} for name in expected]
                require(
                    len(set.intersection(*streams_per_kernel)) >= 2,
                    "gated forward, dX and fold did not share both default and selected streams",
                )
            elif index == 1:
                require(
                    len({e[1] for e in selected}) == 1,
                    "gate and QK launches used different streams",
                )
        evidence.append(record)
    save(out / f"{mode}-trace.json", evidence)


def external_fold(out, target, canary=False):
    mode = "canary-call" if canary else "fold-call"
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        mode,
        str(out),
        "--platform",
        target,
    ]
    if target == "sm90":
        subprocess.run(
            [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "-o",
                str(out / "vjp-257"),
                *command,
            ],
            check=True,
        )
        reports = [("vjp-kernels.csv", "cuda_gpu_trace")]
        if not canary:
            reports += [
                ("vjp-ranges.csv", "nvtx_pushpop_trace"),
                ("vjp-apis.csv", "cuda_api_trace"),
            ]
        for name, report in reports:
            with (out / name).open("w") as stream:
                subprocess.run(
                    [
                        "nsys",
                        "stats",
                        "--report",
                        report,
                        "--format",
                        "csv",
                        str(out / "vjp-257.nsys-rep"),
                    ],
                    stdout=stream,
                    check=True,
                )
    else:
        subprocess.run(
            [
                "rocprofv3",
                "--hip-trace",
                "--kernel-trace",
                *([] if canary else ["--marker-trace"]),
                "--output-directory",
                str(out),
                "--output-format",
                "csv",
                "--",
                *command,
            ],
            check=True,
        )
    profiled_folds(out, target, canary=canary)


@contextmanager
def roctx_range(label):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    roctx.roctxRangePop.argtypes = []
    require(roctx.roctxRangePushA(label.encode()) >= 0, f"could not enter ROCTx range {label}")
    try:
        yield
    finally:
        require(roctx.roctxRangePop() >= 0, f"could not exit ROCTx range {label}")


def native_lowering(out, target, binary):
    if target == "sm90":
        with (out / "native.sass").open("w") as result:
            command = ["cuobjdump", "--dump-sass", str(binary)]
            # Keep the three qualified functions and discard unrelated SASS while streaming.
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                keep = False
                for line in process.stdout:
                    if "Function :" in line:
                        keep = any(name in line for name in (*GATED_NAMES, FOLD[target]))
                    elif line.startswith("Fatbin"):
                        keep = False
                    if keep:
                        result.write(line)
                require(process.wait() == 0, "cuobjdump failed")
        text = (out / "native.sass").read_text()
        require(
            all(name in text for name in (*GATED_NAMES, FOLD[target])), "native lowering incomplete"
        )


def capture_jit(out, cache, target):
    names = (*GATES_NAMES, *GATED_NAMES, FOLD[target])
    asm_ext = ".amdgcn" if target == "gfx950" else ".ptx"
    for compiled in sorted(cache.glob("*/*" + asm_ext)):
        if not any(name in compiled.name for name in names):
            continue
        directory = out / compiled.parent.name
        directory.mkdir(parents=True, exist_ok=True)
        for artifact in sorted(compiled.parent.glob(compiled.stem + ".*")):
            if artifact.suffix in {
                asm_ext,
                ".ttir",
                ".ttgir",
                ".llir",
                ".json",
                ".hsaco",
                ".cubin",
            }:
                shutil.copy2(artifact, directory)


def diagnostic(out, cpu):
    from dataclasses import replace
    from rl_engine.ops.linear_attn import gdn_gated_rmsnorm
    from tools.validation.operators.probe_gdn_gated_rmsnorm_dx import (
        _cases,
        _evaluate,
        _oracle,
        _sample,
    )
    from tests.models.qwen4.test_gdn_gated_norm import _golden_fp32

    device = "cpu" if cpu else "cuda"
    rows = {}
    for case in _cases():
        if not case.name.startswith("mixed-exponent"):
            continue
        moved = replace(
            case, **{name: getattr(case, name).to(device) for name in ("x", "z", "dy", "weight")}
        )
        rows[case.name] = {
            "candidate": _sample(_evaluate(gdn_gated_rmsnorm, moved), case.sample_lanes),
            "math": _sample(_oracle(case), case.sample_lanes),
        }
    x = torch.ones(1, 32, 128, device=device)
    z = torch.zeros_like(x)
    w = torch.ones(128, device=device, requires_grad=True)
    upstream = torch.ones(32, device=device)
    upstream[0], upstream[-1] = 2.0**27, -(2.0**27)
    dy = upstream.view(1, 32, 1).expand_as(x)
    (local,) = torch.autograd.grad(gdn_gated_rmsnorm(x, z, w, eps=3.0), w, dy)
    # Use the same registered FP32 reference and cancellation witness as the frozen test.
    wc = w.detach().cpu().requires_grad_()
    (reference,) = torch.autograd.grad(_golden_fp32(x.cpu(), z.cpu(), wc, eps=3.0), wc, dy.cpu())
    rows["cancellation"] = {
        "candidate": local[0].item(),
        "registered_cpu": reference[0].item(),
        "math": upstream.double().sum().item() / 4,
    }
    save(out, {"classification": "diagnostic", "device": device, "cases": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "bench",
            "empty",
            "active",
            "external",
            "fold-call",
            "canary",
            "canary-call",
            "lowering",
            "jit",
            "diagnostic",
        ),
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--platform", choices=("sm90", "gfx950"))
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--tokens", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    if args.mode == "bench":
        benchmark(args.out, args.dtype, args.tokens, args.cpu)
    elif args.mode == "diagnostic":
        diagnostic(args.out, args.cpu)
    elif args.mode == "canary-call":
        require((torch.ones(64, device="cuda") + 1).sum().item() == 128, "bad GPU canary")
    elif args.mode == "fold-call":
        step = operations(257, "bf16", "cuda")
        torch.cuda.synchronize()
        trace_range = torch.cuda.nvtx.range if args.platform == "sm90" else roctx_range
        for label in FOLD_RANGES:
            with trace_range(label):
                step()
                torch.cuda.synchronize()
    else:
        args.out.mkdir(exist_ok=True)
        if args.mode in ("external", "canary"):
            external_fold(args.out, args.platform, args.mode == "canary")
        elif args.mode == "jit":
            capture_jit(args.out, args.cache, args.platform)
        elif args.mode == "lowering":
            native_lowering(args.out, args.platform, args.binary)
        else:
            capture(args.out, args.platform, args.mode)


if __name__ == "__main__":
    main()
