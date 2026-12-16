"""Run the three frozen rows serially and persist qualification evidence."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

import common
import matrix
import review
from common import (
    BASE_IMAGES,
    CASES,
    SOURCES,
    check_source,
    git,
    junit,
    load,
    manifest,
    node_output,
    read,
    require,
    save,
    sha,
    sums,
    trace_kernels,
)
from matrix import PYTEST, groups, lock_path
from review import hc, ple

HERE = Path(__file__).resolve().parent
BENCH10 = "benchmarks.operators.embedding.benchmark_qwen4_ple_hash"
BENCH12 = "benchmarks.operators.norm.benchmark_qwen4_hc_combine_norm"
CHECK15 = "tools.validation.operators.check_qw4_15"
LOWER15 = "tools.validation.operators.lower_qw4_15_rocm_fold"
PHASES = {
    "10": ("gate", "benchmark"),
    "12": ("gate",),
    "15": ("test", "replay", "trace", "lowering", "benchmark", "plain-dispatch"),
}
CACHES = {
    "base-checkout",
    "triton-cache",
    "inductor-cache",
    "torch-extensions",
    "cuda-cache",
    "xdg-cache",
    "vjp-257.sqlite",
}
ARTIFACTS = {
    ("10", "gate"): (
        "hash/head.txt",
        "hash/environment.json",
        "hash/hardware.txt",
        "hash/collection.log",
        "hash/device-nodes.txt",
        "hash/pytest.xml",
        "hash/pytest.log",
        "hash/trace.json",
        "hash/exact.json",
        "hash/witness.log",
        "aten-review.json",
    ),
    ("10", "benchmark"): ("benchmark.json",),
    ("12", "gate"): (
        "hc/hc.xml",
        "hc/ws1.xml",
        "hc/hc.log",
        "hc/ws1.log",
        "hc/source.log",
        "hc/target.txt",
        "hc/driver.txt",
        "hc/environment.txt",
        "hc/gate.sha256",
        "hc/provider-trace.json",
        "hc/trace-summary.json",
        "hc/lowering/*/*/*.ttgir",
        "hc/benchmark.json",
        "hc/manual-review.md",
    ),
    ("15", "test"): ("test.xml", "test.collect.log"),
    ("15", "plain-dispatch"): ("plain-dispatch.xml", "plain-dispatch.collect.log"),
    ("15", "replay"): tuple(
        f"ws1/{case}/{name}"
        for case in CASES
        for name in (
            "fixture.pt",
            "input-manifest.json",
            "checker.json",
            "manifest.json",
            "trace.json",
            "candidate.pt",
            "gold.pt",
        )
    )
    + ("diagnostic.log", "target-diagnostic.json"),
    ("15", "trace"): (
        "empty/empty-trace.json",
        "active/active-trace.json",
        "external/vjp-fold.json",
    ),
    ("15", "lowering"): ("jit-index.json",),
    ("15", "benchmark"): tuple(
        f"{dtype}-t{tokens}-{repeat}.json"
        for dtype in ("fp32", "bf16")
        for tokens in (1, 63, 64, 65, 257)
        for repeat in (1, 2, 3)
    ),
}


class Work:
    def __init__(self, source, out, cpu=False):
        self.source = source
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        # Candidate tests also spawn Python by name; prefer the current interpreter's directory.
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(
                (
                    "PYTHON",
                    "VIRTUAL_ENV",
                    "CONDA_",
                    "TRITON_",
                    "TORCH_",
                    "KERNEL_ALIGN_",
                    "RL_KERNEL_",
                    "HSA_OVERRIDE",
                    "HIP_FORCE",
                    "CUDA_FORCE",
                    "CUDA_CACHE",
                )
            )
        }
        require(
            not os.environ.get("HSA_OVERRIDE_GFX_VERSION"), "HSA architecture override is forbidden"
        )
        pythonpath = f"{source}:{HERE / 'isolate'}"
        self.env.update(
            PYTHONPATH=pythonpath,
            QW4_PYTHONPATH=pythonpath,
            QW4_PYTHON=sys.executable,
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            RL_KERNEL_LOG_STREAM="stderr",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PATH=f"{HERE / 'python-bin'}:{Path(sys.executable).parent}:{os.environ['PATH']}",
            TRITON_CACHE_DIR=str(out / "triton-cache"),
            TORCHINDUCTOR_CACHE_DIR=str(out / "inductor-cache"),
            TORCH_EXTENSIONS_DIR=str(out / "torch-extensions"),
            CUDA_CACHE_PATH=str(out / "cuda-cache"),
            XDG_CACHE_HOME=str(out / "xdg-cache"),
        )
        if cpu:
            self.env.update(
                CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES=""
            )

    def call(self, *args, stdout=None, name=None, quiet=False):
        cmd = list(map(str, args))
        log = self.out / (name or f"command-{uuid.uuid4().hex[:8]}.log")
        started = time.time()
        with log.open("w") as err:
            result = subprocess.run(
                cmd,
                cwd=self.source,
                env=self.env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=err,
                check=False,
            )
        if stdout:
            Path(stdout).write_text(result.stdout)
        with log.open("a") as stream:
            if not stdout:
                stream.write(result.stdout)
        with (self.out / "commands.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "argv": cmd,
                        "started": started,
                        "seconds": time.time() - started,
                        "exit": result.returncode,
                        "log": log.name,
                    }
                )
                + "\n"
            )
        if not quiet:
            print(f"{self.source.name}: {cmd[1:4]} rc={result.returncode} ({log})", flush=True)
        result.check_returncode()
        return result

    def py(self, *args, **kwargs):
        return self.call(sys.executable, "-B", *args, **kwargs)


def node_check(work, nodes, group, run_tests):
    output = work.py(
        "-m", "pytest", *PYTEST, "--collect-only", *nodes, stdout=work.out / f"{group}.collect.log"
    )
    require(node_output(output.stdout) == nodes, f"{group}: exact collection changed")
    if run_tests:
        xml = work.out / f"{group}.xml"
        work.py("-m", "pytest", *PYTEST, "-rs", *nodes, "--junitxml", xml)
        junit(xml, nodes)


def matrix_check(work, root, row, target, run_tests=False, generate=False):
    selection = groups(work, row, target)
    for group, nodes in selection.items():
        path = lock_path(root, row, target, group)
        require(nodes, f"empty matrix: {row} {target} {group}")
        if generate:
            path.parent.mkdir(exist_ok=True)
            path.write_text("\n".join(nodes) + "\n")
        else:
            require(read(path) == nodes, f"selection differs from frozen node list {path}")
        node_check(work, nodes, group, run_tests)


def check_context(root):
    context = (root / "context.json").read_bytes()
    receipt = json.loads(context)
    require(
        receipt["base_images"] == BASE_IMAGES
        and receipt["sources"] == {k: list(v) for k, v in SOURCES.items()},
        "context identity differs",
    )
    for name, digest in receipt["files"].items():
        require(sha(root / name) == digest, f"context file changed: {name}")
    tool_files = {
        name.removeprefix("tools/"): digest
        for name, digest in receipt["files"].items()
        if name.startswith("tools/")
    }
    for script in (
        Path(__file__),
        Path(common.__file__),
        Path(matrix.__file__),
        Path(review.__file__),
    ):
        require(script.resolve().parent == HERE, f"foreign runner module: {script}")
    executing = {
        path.relative_to(HERE).as_posix()
        for path in HERE.rglob("*")
        if path.is_file()
        and not {"__pycache__", ".ruff_cache", ".pytest_cache"}.intersection(path.parts)
    }
    require(executing == tool_files.keys(), "executing tool file set differs from context")
    for name, digest in tool_files.items():
        require(sha(HERE / name) == digest, f"executing tool differs from context: {name}")
    require(os.access(HERE / "python-bin/python", os.X_OK), "Python gate wrapper is not executable")
    return context


def preflight(work, root, row, target, gpu):
    build = root / "native" / row / "build.json"
    native = target == "sm90" and row != "10"
    receipt = load(build) if native else None
    if native:
        require(
            receipt["head"] == SOURCES[row][0]
            and receipt["tree"] == SOURCES[row][2]
            and receipt["base_image"] == BASE_IMAGES[target]
            and receipt["builder_sha256"] == sha(HERE / "native.py")
            and receipt["build_log_sha256"] == sha(build.with_name("build.log")),
            "wrong native provenance",
        )
    check_source(work.source, root / "inputs", row, receipt["binary"] if native else None)
    if gpu:
        require(
            "/stubs" not in work.env.get("LD_LIBRARY_PATH", ""),
            "driver stub in runtime library search path",
        )
    if row == "12":
        release = root / "inputs" / manifest(row)
        sums(release / "gate.sha256", release)
        if target == "gfx950":
            locked = load(root / "context.json")["files"]
            for name in ("qw4-12-target-gate.sh", "qw4-12-target-trace.py"):
                overlay = f"inputs/qw4-12-gfx950/{name}"
                require(
                    overlay in locked and sha(root / overlay) == locked[overlay],
                    f"missing or changed QW4-12 hardware overlay: {overlay}",
                )
    args = ["--native", build] if native and gpu else []
    if native and not gpu:
        args = ["--native-static", build]
    work.py(HERE / "platform_check.py", row, target, work.out, *args, *(["--gpu"] if gpu else []))
    if native:
        binary = work.source / receipt["binary"]
        work.call("cuobjdump", "--list-elf", binary, stdout=work.out / "extension-elf.txt")
        dynamic = work.call(
            "readelf", "-d", binary, stdout=work.out / "extension-dynamic.txt"
        ).stdout
        require(
            "sm_90" in (work.out / "extension-elf.txt").read_text()
            and all("/stubs" not in line for line in dynamic.splitlines() if "PATH" in line),
            "native ELF architecture or runtime search path differs",
        )
        work.call("ldd", binary, stdout=work.out / "extension-ldd.txt")
        shutil.copy2(build, work.out / "extension-build.json")
        shutil.copy2(build.with_name("build.log"), work.out / "extension-build.log")
        if gpu:
            shutil.copy2(binary, work.out / binary.name)
    runtime = load(work.out / "runtime.json")
    return runtime


def cpu_check(root, out, rows, mode):
    check_context(root)
    for row in rows:
        work = Work(root / "source" / row, out / row, cpu=True)
        if mode in ("nodes", "cpu-check"):
            for target in ("cpu", *BASE_IMAGES):
                matrix_check(
                    work,
                    root,
                    row,
                    target,
                    generate=mode == "nodes",
                    run_tests=(mode == "cpu-check" and target == "cpu"),
                )
        if mode == "nodes":
            continue
        if mode == "image-check":
            raise AssertionError("platform is required for image-check")
        preflight(work, root, row, "cpu", False)
        if row == "10":
            work.py(
                "-m",
                BENCH10,
                "--device",
                "cpu",
                "--warmup",
                "1",
                "--iterations",
                "1",
                "--groups",
                "1",
                stdout=work.out / "benchmark.json",
            )
        if row == "12":
            work.py(
                "-m",
                BENCH12,
                "--device",
                "cpu",
                "--tokens",
                "1",
                "--warmup",
                "1",
                "--iterations",
                "1",
                "--samples",
                "1",
                stdout=work.out / "benchmark.json",
            )
        if row == "15":
            replay15(work, root, "pytorch", load(work.out / "runtime.json"))
            work.py(HERE / "target15.py", "bench", work.out / "benchmark.json", "--cpu")
            work.py(HERE / "target15.py", "diagnostic", work.out / "diagnostic.json", "--cpu")
        benchmark_report(row, work.out / "benchmark.json", cpu=True)


def replay15(work, root, provider, runtime):
    for case in CASES:
        dtype, tokens = case.split("-t")
        fixture = root / "inputs/fixtures" / case / "fixture.pt"
        out = work.out / "ws1" / case
        work.py(
            "-m",
            CHECK15,
            "--backend",
            provider,
            "--dtype",
            dtype,
            "--tokens",
            tokens,
            "--fixture",
            fixture,
            "--out",
            out,
            name=f"ws1-{case}.log",
        )
        frozen = fixture.with_name("input-manifest.json")
        verify_checker(out, provider, runtime.get("native"), load(frozen))
        shutil.copy2(frozen, out / "input-manifest.json")
        if provider != "pytorch":
            gold = fixture.with_name("frozen-gold.pt")
            shutil.copy2(gold, out / gold.name)
            verify_frozen_gold(out, load(frozen))


def verify_checker(out, provider, native, frozen=None):
    receipt = load(out / "manifest.json")
    require(load(out / "checker.json")["passed"] is True, f"{out}: WS1 checker failed")
    if frozen is not None:
        require(
            receipt["inputs"] == frozen["inputs"]
            and receipt["gold_source_sha256"] == frozen["gold_source_sha256"],
            f"{out}: fixture or gold source differs from the freeze",
        )
        if provider == "pytorch":
            require(
                receipt["gold_tensors"] == frozen["gold_tensors"],
                f"{out}: CPU gold tensors differ from the freeze",
            )
    require(
        receipt["fallback"] is False
        and receipt["requested_provider"] == receipt["actual_provider"] == provider,
        f"{out}: provider fallback/unverified",
    )
    require(
        receipt["checker_sha256"] == sha(out / "checker.json")
        and receipt["execution_trace_sha256"] == sha(out / "trace.json"),
        "checker sidecar hash differs",
    )
    if provider != "pytorch":
        data = trace_kernels(out / "trace.json")
        names = (
            "rmsnorm_gated_fwd_kernel",
            "rmsnorm_gated_bwd_dx_kernel",
            "reduce_rows_fp32_left_fold" if provider == "cuda" else "_rmsnorm_gated_dw_fold",
        )
        require(set(receipt["kernels"]) == set(names), "missing checker kernel sidecars")
        streams = set()
        for name in names:
            actual = [k for k in data if name in k["name"]]
            require(
                len(actual) == 1 and len(receipt["kernels"][name]) == 1,
                f"{name}: checker trace must show one launch",
            )
            (kernel,) = actual
            (summary,) = receipt["kernels"][name]
            require(
                summary
                == {
                    "name": kernel["name"],
                    "stream": kernel["args"].get("stream"),
                    "correlation": kernel["args"].get("correlation"),
                    "duration_us": kernel["dur"],
                }
                and summary["stream"] is not None
                and summary["correlation"] is not None,
                f"{name}: mismatched actual launch",
            )
            streams.add(summary["stream"])
        require(len(streams) == 1, f"{out}: checker kernels ran on different streams")
    if native:
        observed = receipt["native_extension"]
        require(
            observed
            and observed["abi"] == native["abi"] == 3
            and native["path"] == observed["path"]
            and native["sha256"] == observed["sha256"],
            "checker loaded a different CUDA binary",
        )


def verify_frozen_gold(out, frozen):
    import torch

    gold_path = out / "frozen-gold.pt"
    gold = torch.load(gold_path, map_location="cpu", weights_only=True)
    actual = torch.load(out / "candidate.pt", map_location="cpu", weights_only=True)
    names = ("y", "x", "z", "weight")
    require(set(names) == gold.keys() == actual.keys(), "invalid replay tensor keys")
    report = load(out / "checker.json")
    (candidate,) = report["candidates"]
    (case,) = candidate["cases"]
    comparisons = {}
    for index, (name, check) in enumerate(zip(names, case["outputs"], strict=True)):
        reference = gold[name]
        data = reference.contiguous().view(torch.uint8).numpy().tobytes()
        require(
            frozen["gold_tensors"][name]
            == {
                "sha256": sha256(data).hexdigest(),
                "shape": list(reference.shape),
                "dtype": str(reference.dtype),
            },
            f"{out}: frozen CPU tensor hash or metadata differs for {name}",
        )
        require(
            actual[name].shape == reference.shape
            and list(reference.shape) == check["shape"]
            and str(actual[name].dtype) == check["candidate_dtype"]
            and str(reference.dtype) == check["gold_dtype"]
            and check["output_index"] == index
            and check["message"] == ("" if index == 0 else f"gradient:{name}")
            and check["judgment"] == ("forward_accuracy" if index == 0 else "gradient_accuracy")
            and check["passed"] is True,
            f"{out}: inconsistent WS1 judgment for {name}",
        )
        lhs, rhs = actual[name].float(), reference.float()
        atol, rtol = check["atol"], check["rtol"]
        # Compare logical FP32 bytes after widening a BF16 candidate to the gold dtype.
        mismatched = lhs.contiguous().view(torch.int32) != rhs.contiguous().view(torch.int32)
        indices = mismatched.nonzero()
        comparisons[name] = {
            "passed": torch.allclose(lhs, rhs, atol=atol, rtol=rtol),
            "atol": atol,
            "rtol": rtol,
            "max_abs_error": (lhs - rhs).abs().max().item(),
            "raw_mismatch_count": indices.shape[0],
            "first_mismatch_index": indices[0].tolist() if len(indices) else None,
            "candidate_dtype": str(actual[name].dtype),
            "gold_dtype": str(reference.dtype),
        }
    passed = all(result["passed"] for result in comparisons.values())
    save(
        out / "frozen-cpu-check.json",
        {
            "passed": passed,
            "frozen_gold_sha256": sha(gold_path),
            "candidate_sha256": sha(out / "candidate.pt"),
            "checker_sha256": sha(out / "checker.json"),
            "comparisons": comparisons,
        },
    )
    require(passed, f"{out}: candidate differs from frozen CPU gold beyond WS1 tolerances")


def execute(work, root, row, target, phase, runtime, completed):
    out = work.out
    inputs = root / "inputs"
    if row == "10":
        if phase == "gate":
            work.call("bash", "scripts/validate_qwen4_ple_hash.sh", runtime["sku"], out / "hash")
            junit(out / "hash/pytest.xml", read(lock_path(root, row, target, "test")))
            ple(out / "hash", out / "aten-review.json")
        else:
            work.py(
                "-m",
                BENCH10,
                "--device",
                "cuda",
                "--warmup",
                "20",
                "--groups",
                "5",
                "--iterations",
                "100",
                stdout=out / "benchmark.json",
            )
            benchmark_report(row, out / "benchmark.json")
        return
    if row == "12":
        if runtime.get("native"):
            work.env["QW4_NATIVE_SHA256"] = runtime["native"]["sha256"]
        gate_dir = inputs / "qw4-12-gfx950" if target == "gfx950" else inputs
        work.call(
            "bash", gate_dir / "qw4-12-target-gate.sh", target, out / "hc", inputs / manifest(row)
        )
        for group in ("hc", "ws1"):
            junit(out / "hc" / f"{group}.xml", read(lock_path(root, row, target, group)))
        hc(out / "hc", target)
        benchmark_report(row, out / "hc/benchmark.json")
        return
    if phase == "plain-dispatch":
        nodes = read(lock_path(root, row, target, phase))
        try:
            node_check(work, nodes, phase, True)
        except (ValueError, subprocess.SubprocessError):
            source = out / "base-checkout"
            work.call("git", "clone", "--no-hardlinks", "--no-tags", root / "base/15", source)
            baseline = Work(source, out / "baseline")
            require(
                git(source, "rev-parse", "HEAD") == SOURCES["15"][1],
                "wrong plain dispatch baseline",
            )
            if target == "sm90":
                build = Work(source, out / "baseline-build", cpu=True)
                build.py(HERE / "native.py", "15", build.out / "native", "--baseline")
            node_check(baseline, nodes, phase, True)
            raise
    elif phase == "test":
        node_check(work, read(lock_path(root, row, target, phase)), phase, True)
        work.py(
            HERE / "target15.py",
            "jit",
            out / "jit",
            "--platform",
            target,
            "--cache",
            work.env["TRITON_CACHE_DIR"],
        )
    elif phase == "replay":
        replay15(work, root, "cuda" if target == "sm90" else "triton", runtime)
        work.py(
            "-m",
            "tools.validation.operators.probe_gdn_gated_rmsnorm_dx",
            stdout=out / "diagnostic.log",
        )
        work.py(HERE / "target15.py", "diagnostic", out / "target-diagnostic.json")
        if target == "gfx950":
            work.py(
                HERE / "target15.py",
                "jit",
                out / "jit",
                "--platform",
                target,
                "--cache",
                work.env["TRITON_CACHE_DIR"],
            )
    elif phase == "trace":
        for mode in ("empty", "active", "external"):
            work.py(HERE / "target15.py", mode, out / mode, "--platform", target)
    elif phase == "lowering":
        if target == "gfx950":
            work.py("-m", LOWER15, "--out", out / "offline")
        needed = ("test", "replay") if target == "gfx950" else ("test",)
        index = {}
        for key in needed:
            require(
                key in completed, f"lowering requires verified {key}; include it or use --resume"
            )
            files = load(completed[key] / "receipt.json")["files"]
            index[key] = {name: digest for name, digest in files.items() if name.startswith("jit/")}
            require(index[key], f"required {key} JIT artifacts missing")
        extension = ".ptx" if target == "sm90" else ".amdgcn"
        names = {
            Path(name).stem
            for files in index.values()
            for name in files
            if name.endswith(extension)
        }
        expected = ("_gdn_gates_kernel", "_gdn_l2norm_kernel")
        if target == "gfx950":
            expected += (
                "_rmsnorm_gated_fwd_kernel",
                "_rmsnorm_gated_bwd_dx_kernel",
                "_rmsnorm_gated_dw_fold",
            )
        require(
            set(expected) <= set(names),
            f"missing actual JIT lowering for {set(expected) - set(names)}",
        )
        save(out / "jit-index.json", index)
        if target == "sm90":
            work.py(
                HERE / "target15.py",
                "lowering",
                out,
                "--platform",
                target,
                "--binary",
                runtime["native"]["path"],
            )
    else:
        for dtype in ("fp32", "bf16"):
            for tokens in (1, 63, 64, 65, 257):
                for repeat in (1, 2, 3):
                    report = out / f"{dtype}-t{tokens}-{repeat}.json"
                    work.py(
                        HERE / "target15.py", "bench", report, "--dtype", dtype, "--tokens", tokens
                    )
                    benchmark_report(row, report)


def files_in(root):
    for entry in sorted(root.iterdir()):
        if entry.name in CACHES or entry.is_symlink():
            continue
        if entry.is_dir():
            yield from files_in(entry)
        elif entry.is_file() and entry.name != "receipt.json":
            yield entry


def required_artifacts(row, phase, out, platform):
    patterns = ARTIFACTS[row, phase]
    if (row, phase) == ("15", "replay"):
        patterns += tuple(
            f"ws1/{case}/{name}"
            for case in CASES
            for name in ("frozen-gold.pt", "frozen-cpu-check.json")
        )
    if (row, phase) == ("15", "trace"):
        patterns += ("empty/empty-0.json", "empty/empty-1.json") + tuple(
            f"active/active-{i}.json" for i in range(6)
        )
        patterns += (
            (
                "empty/empty-2.json",
                "external/vjp-257.nsys-rep",
                "external/vjp-kernels.csv",
                "external/vjp-ranges.csv",
                "external/vjp-apis.csv",
            )
            if platform == "sm90"
            else (
                "external/**/*kernel_trace.csv",
                "external/**/*hip_api_trace.csv",
                "external/**/*marker_api_trace.csv",
            )
        )
    if (row, phase) == ("15", "lowering"):
        patterns += (
            ("native.sass",)
            if platform == "sm90"
            else tuple(
                f"offline/gfx950-ordered-fold-{dtype}.{ext}"
                for dtype in ("bf16", "fp32")
                for ext in ("ttir", "llir", "amdgcn", "hsaco")
            )
        )
    if row == "15" and (phase == "test" or (phase == "replay" and platform == "gfx950")):
        patterns += ("jit/*/*.llir", "jit/*/*.ttir")
        patterns += ("jit/*/*.ptx",) if platform == "sm90" else ("jit/*/*.amdgcn", "jit/*/*.hsaco")
    if (row, phase) == ("12", "gate"):
        patterns += (
            ("hc/lowering/*/*/*.ptx",) if platform == "sm90" else ("hc/lowering/*/*/*.amdgcn",)
        )
    for pattern in patterns:
        require(
            any(p.is_file() and p.stat().st_size and not p.is_symlink() for p in out.glob(pattern)),
            f"missing evidence: {out}/{pattern}",
        )


def benchmark_report(row, path, *, cpu=False):
    data = load(path)
    if row == "10":
        cases = data["results"]
        require(
            len(cases) == 5
            and all(
                c["tokens_per_second"] > 0 and (cpu or c["peak_incremental_gpu_bytes"] is not None)
                for c in cases
            ),
            "QW4-10 benchmark missing samples, throughput or allocation",
        )
    elif row == "12":
        cases = data["cases"]
        require(
            len(cases) == (1 if cpu else 10)
            and all(
                c[direction]["median_tokens_per_s"] > 0
                and (cpu or c[direction]["vram"]["peak_allocated_bytes"] > 0)
                for c in cases
                for direction in ("forward", "backward")
            ),
            "QW4-12 benchmark samples missing",
        )
    else:
        require(
            data["tokens_per_second"] > 0
            and data["wall_seconds"] > 0
            and (
                cpu
                or (data["warmup"], data["iterations"]) == (5, 20)
                and data["peak_allocated_bytes"] > 0
            ),
            "QW4-15 benchmark samples missing",
        )


def receipt(out, identity, phase):
    files = {str(p.relative_to(out)): sha(p) for p in files_in(out)}
    require(files, f"empty phase: {out}")
    save(out / "receipt.json", {"phase": phase, "identity": identity, "files": files})


def verify_phase(out, identity, phase):
    record = load(out / "receipt.json")
    require(isinstance(record, dict), "phase receipt must be a JSON object")
    require(record["phase"] == phase and record["identity"] == identity, "phase identity differs")
    required_artifacts(identity["row"], phase, out, identity["platform"])
    actual = {str(p.relative_to(out)): sha(p) for p in files_in(out)}
    require(record["files"] == actual and actual, f"phase files changed: {out}")


@contextmanager
def row_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def resume_phases(row_root, attempt, identity):
    row = identity["row"]
    completed = {}
    for prior in sorted(row_root.iterdir(), reverse=True):
        if prior >= attempt or not (prior / "identity.json").is_file():
            continue
        try:
            observed = load(prior / "identity.json")
        except (ValueError, OSError) as exc:
            print(f"Ignoring damaged identity {prior}: {exc}", file=sys.stderr)
            continue
        if observed != identity:
            continue
        for phase in PHASES[row]:
            path = prior / phase
            if phase in completed or not (path / "receipt.json").is_file():
                continue
            try:
                verify_phase(path, identity, phase)
            except (ValueError, OSError, KeyError) as exc:
                print(f"Ignoring damaged receipt {path}: {exc}", file=sys.stderr)
            else:
                completed[phase] = path
    invalidate_stale_lowering(identity["platform"], completed)
    return completed


def invalidate_stale_lowering(target, completed):
    if "lowering" not in completed:
        return
    needed = ("test", "replay") if target == "gfx950" else ("test",)
    expected = {}
    for phase in needed:
        if phase not in completed:
            break
        files = load(completed[phase] / "receipt.json")["files"]
        expected[phase] = {
            name: digest for name, digest in files.items() if name.startswith("jit/")
        }
    else:
        try:
            if load(completed["lowering"] / "jit-index.json") == expected:
                return
        except (ValueError, OSError):
            pass
    print("Ignoring lowering receipt with stale JIT references", file=sys.stderr)
    del completed["lowering"]


def run_row(args, root, row, context):
    row_root = args.out / args.platform / row
    with row_lock(row_root):
        attempt = row_root / f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        host = Work(root / "source" / row, attempt / "preflight")
        status = attempt / "status.json"
        save(
            status,
            {
                "state": "running",
                "batch": args.batch,
                "row": row,
                "platform": args.platform,
                "image": args.image,
            },
        )
        try:
            runtime = preflight(host, root, row, args.platform, True)
            if row == "10":
                host.call("nvidia-smi" if args.platform == "sm90" else "rocminfo")
            if row == "15":
                host.call("nsys" if args.platform == "sm90" else "rocprofv3", "--version")
                if args.mode == "preflight":
                    host.py(
                        HERE / "target15.py",
                        "canary",
                        host.out / "external-canary",
                        "--platform",
                        args.platform,
                    )
            matrix_check(host, root, row, args.platform)
            identity = {
                "batch": args.batch,
                "row": row,
                "platform": args.platform,
                "image": args.image,
                "source": SOURCES[row][0],
                "base": SOURCES[row][1],
                "base_image": BASE_IMAGES[args.platform],
                "context": sha256(context).hexdigest(),
                "runtime": runtime,
            }
            (attempt / "context.json").write_bytes(context)
            # JSON normalizes tuples in the build/runtime receipt.
            save(attempt / "identity.json", identity)
            identity = load(attempt / "identity.json")
            completed = resume_phases(row_root, attempt, identity) if args.resume else {}
            if args.mode == "run":
                phases = [phase for phase in PHASES[row] if not args.phase or phase in args.phase]
                failed = []
                for phase in phases:
                    if phase in completed:
                        continue
                    work = Work(host.source, attempt / phase)
                    work.env["QW4_ENV_ID"] = args.image
                    try:
                        execute(work, root, row, args.platform, phase, runtime, completed)
                        required_artifacts(row, phase, work.out, args.platform)
                        receipt(work.out, identity, phase)
                    except (ValueError, subprocess.SubprocessError, OSError, KeyError) as exc:
                        failed.append(f"{phase}: {exc}")
                        if phase != "plain-dispatch":
                            break
                    else:
                        completed[phase] = work.out
                require(not failed, "; ".join(failed))
            state = (
                "execution_complete_review_pending"
                if set(completed) == set(PHASES[row])
                else "partial"
                if args.mode == "run"
                else "preflight_complete"
            )
            save(
                status,
                {
                    "state": state,
                    "identity": identity,
                    "phases": {
                        phase: str(path.relative_to(row_root)) for phase, path in completed.items()
                    },
                },
            )
        except (ValueError, OSError, subprocess.SubprocessError, KeyError) as exc:
            save(
                status,
                {
                    "state": "failed",
                    "batch": args.batch,
                    "row": row,
                    "platform": args.platform,
                    "image": args.image,
                    "error": str(exc),
                },
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("nodes", "cpu-check", "image-check", "preflight", "run"))
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--platform", choices=BASE_IMAGES)
    parser.add_argument("--row", choices=SOURCES, action="append")
    parser.add_argument(
        "--phase",
        choices=sorted({p for phases in PHASES.values() for p in phases}),
        action="append",
    )
    parser.add_argument("--image")
    parser.add_argument("--batch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    root = args.root.resolve()
    rows = [row for row in SOURCES if not args.row or row in args.row]
    if args.phase:
        rows = [row for row in rows if set(args.phase).intersection(PHASES[row])]
        require(
            rows and set(args.phase) <= {p for row in rows for p in PHASES[row]},
            "phase/row scope is empty",
        )
    if args.mode in ("nodes", "cpu-check"):
        cpu_check(root, args.out, rows, args.mode)
        return 0
    require(args.platform, "--platform is required")
    context = check_context(root)
    if args.mode == "image-check":
        for row in rows:
            work = Work(root / "source" / row, args.out / row, cpu=True)
            preflight(work, root, row, args.platform, False)
            matrix_check(work, root, row, args.platform)
        if args.platform == "gfx950" and "15" in rows:
            work.py("-m", LOWER15, "--out", work.out / "offline")
        return 0
    require(
        args.batch and re.fullmatch(r"[A-Za-z0-9._-]+", args.batch), "valid --batch is required"
    )
    require(
        args.image and re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", args.image),
        "immutable --image required",
    )
    failures = []
    with row_lock(args.out / args.platform):
        for row in rows:
            try:
                run_row(args, root, row, context)
            except (ValueError, OSError, subprocess.SubprocessError, KeyError) as exc:
                print(f"QW4-{row} failed: {exc}", file=sys.stderr, flush=True)
                failures.append(row)
                if args.fail_fast:
                    break
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
