"""Check that raw observed trace data and exported lowering can be read together."""

import hashlib
from pathlib import Path
import struct

from common import load, require, save


def ple(out, report):
    trace = load(out / "trace.json")["traceEvents"]
    marks = [
        event
        for event in trace
        if event.get("cat") == "user_annotation" and event["name"] == "QW4-10 ple_ngram_hash"
    ]
    require(len(marks) == 1, "PLE trace needs the frozen operator range")
    (mark,) = marks
    cpu = {
        event["args"].get("External id"): event["name"]
        for event in trace
        if event.get("cat") == "cpu_op"
        and event["tid"] == mark["tid"]
        and mark["ts"] <= event["ts"] <= mark["ts"] + mark["dur"]
    }
    ops = {f"aten::{name}" for name in ("searchsorted", "index", "mul", "bitwise_xor", "remainder")}
    launch = {
        event["args"].get("correlation")
        for event in trace
        if event.get("cat") in {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"}
        and "launch" in event["name"].lower()
    }
    kernels = []
    for event in trace:
        if event.get("cat") != "kernel":
            continue
        args = event["args"]
        op = cpu.get(args.get("External id", -1))
        if op in ops and args.get("correlation") in launch and args.get("stream") is not None:
            kernels.append(
                {
                    "op": op,
                    "name": event["name"],
                    "stream": args["stream"],
                    "correlation": args["correlation"],
                    "duration_us": event["dur"],
                }
            )
    require(
        {event["op"] for event in kernels} == ops
        and len({event["stream"] for event in kernels}) == 1,
        "missing correlated ATen kernel or wrong stream",
    )
    exact = load(out / "exact.json")

    def hash_rows(rows):
        require(len(rows) == 11 and all(len(row) == 16 for row in rows), "wrong PLE raw row shape")
        return hashlib.sha256(b"".join(struct.pack("<16q", *row) for row in rows)).hexdigest()

    published = "bed802c8ac13760993eefde708d08f2a717081c5c6596f061a1dab6fcea9f04e"
    require(
        exact["mismatch_count"] == 0
        and exact["sha256"] == exact["oracle_sha256"] == published
        and hash_rows(exact["rows"]) == hash_rows(exact["expected_rows"]) == published,
        "PLE raw row witness failed",
    )
    save(report, {"raw_rows_sha256": published, "kernels": kernels})


def hc(out, platform, historical=False):
    summary = load(out / "trace-summary.json")
    trace = load(out / "provider-trace.json")["traceEvents"]
    require(any(e.get("cat") == "kernel" for e in trace), "HC trace needs device kernels")
    variants = {
        "update",
        "injected_norm_bfloat16",
        "injected_norm_float32",
        "norm_only_bfloat16",
        "norm_only_float32",
        "sum_hidden_mean",
        "sum_hidden_sum",
    }
    observed = set()
    for variant, digest in summary["launch_variants"]:
        require(variant in variants and Path(digest).name == digest, "invalid HC lowering identity")
        observed.add(variant)
        directory = out / "lowering" / variant / digest
        suffixes = (".ttgir", ".llir", ".amdgcn" if platform == "gfx950" else ".ptx")
        for ext in suffixes:
            (file,) = directory.glob(f"*{ext}")
            require(file.stat().st_size, f"empty {file}")
        require(load(directory / "metadata.json")["constexprs"], "missing compiled constants")
    require(observed == variants, f"missing HC variants: {variants - observed}")
    if not historical:
        require(
            summary["native_fold_device_kernels"] == (8 if platform == "sm90" else 0),
            "HC trace fold count differs",
        )


def profiled_folds(out, target, *, canary=False):
    import csv
    import re

    def records(path, field):
        header = None
        for row in csv.reader(path.read_text().splitlines()):
            fields = [re.sub("[^a-z0-9]", "", name.lower()) for name in row]
            if field in fields:
                header = fields
            elif header and len(row) == len(header):
                yield dict(zip(header, row, strict=True))

    if target == "sm90":
        reports = [out / "vjp-kernels.csv"]
        kernels = list(records(reports[0], "corrid"))
        if canary:
            require(
                any("elementwise" in row["name"] for row in kernels),
                "no external CUDA canary kernel",
            )
            return
        fold = "reduce_rows_fp32_left_fold"
        selected = [row for row in kernels if fold in row["name"]]
        matches = [
            {
                "name": row["name"],
                "correlation": int(row["corrid"]),
                "duration_ns": int(
                    next(row[key] for key in ("durationns", "duration") if key in row)
                ),
                "stream": row["strm"],
            }
            for row in selected
        ]
    else:
        reports = sorted(out.rglob("*kernel_trace.csv"))
        apis = sorted(out.rglob("*hip_api_trace.csv"))
        require(reports and apis, "missing rocprofv3 device or HIP API trace")
        kernels = [row for report in reports for row in records(report, "kernelname")]
        if canary:
            require(
                any("elementwise" in row["kernelname"] for row in kernels),
                "no external ROCm canary kernel",
            )
            return
        fold = "_rmsnorm_gated_dw_fold"
        selected = [row for row in kernels if fold in row["kernelname"]]
        launches = {
            int(row["correlationid"])
            for report in apis
            for row in records(report, "function")
            if "launch" in row["function"].lower()
        }
        matches = [
            {
                "name": row["kernelname"],
                "correlation": int(row["correlationid"]),
                "duration_ns": int(row["endtimestamp"]) - int(row["starttimestamp"]),
                "stream": row.get("streamid") or row["queueid"],
            }
            for row in selected
        ]
        require(
            all(row["correlation"] in launches for row in matches),
            "fold kernel missing HIP launch association",
        )

    require(
        len(matches) == 2
        and len({row["correlation"] for row in matches}) == 2
        and all(row["duration_ns"] > 0 and row["stream"] for row in matches),
        f"expected two distinct timed {fold} launches, got {matches}",
    )
    save(
        out / "vjp-fold.json",
        {
            "launch_count": 2,
            "warmup": 1,
            "timed": 1,
            "expected_kernel": fold,
            "records": matches,
            "reports": [str(p.relative_to(out)) for p in reports],
        },
    )
