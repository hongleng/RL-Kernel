"""Exercise evidence failures and replay historical trace/IR without a GPU."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

from common import BASE_IMAGES, SOURCES, junit, load, require, save, sha
from evidence import scope, verify_tree
from platform_check import amd_sku
from prepare import prepare_hc_gfx950
from review import hc, ple, profiled_folds
from run import Work, check_context, receipt, resume_phases, verify_checker

HERE = Path(__file__).resolve().parent
IMAGE = "ghcr.io/hongleng/rl-kernel/qw4-batch-sm90@sha256:" + "0" * 64
BATCH = "qw4-local-failure-rehearsal"


def expected_failure(function, *args, match):
    try:
        function(*args)
    except (ValueError, OSError) as exc:
        require(match in str(exc), f"unexpected failure: {exc}")
        print(f"expected rejection: {exc}")
    else:
        raise ValueError(f"missing rejection: {match}")


def historic(out, publication, ple_root):
    ple(ple_root, out / "sm86-ple-review.json")
    historical = publication / "qw4-12-qualification"
    hc_out = out / "sm86-hc"
    hc_out.mkdir()
    with gzip.open(historical / "sm86-provider-trace.json.gz") as src:
        (hc_out / "provider-trace.json").write_bytes(src.read())
    shutil.copy2(historical / "sm86-trace-summary.json", hc_out / "trace-summary.json")
    with tarfile.open(historical / "sm86-lowering.tar.gz", "r:gz") as archive:
        for member in archive:
            if member.isfile() and member.name.startswith("lowering/"):
                require(".." not in Path(member.name).parts, "unsafe historical member")
                kept = hc_out / member.name
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_bytes(archive.extractfile(member).read())
    hc(hc_out, "sm90", historical=True)
    freeze = publication / "qw4-15-freeze"
    wanted = {
        "runs/sm86-bf16-t5/" + name for name in ("manifest.json", "trace.json", "checker.json")
    }
    wanted.update(
        f"gfx950-offline/gfx950-ordered-fold-{dtype}.{ext}"
        for dtype in ("bf16", "fp32")
        for ext in ("ttir", "llir", "amdgcn", "hsaco")
    )
    checksums = dict(
        line.split(maxsplit=1)[::-1]
        for line in (freeze / "evidence-contents.sha256").read_text().splitlines()
    )
    with tarfile.open(freeze / "local-evidence.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name in wanted:
                require(member.isfile(), "non-file in historical evidence")
                path = out / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())
                require(sha(path) == checksums[member.name], f"wrong archive digest: {member.name}")
                wanted.remove(member.name)
    require(not wanted, f"missing historical members {wanted}")
    checker = out / "runs/sm86-bf16-t5"
    manifest = load(checker / "manifest.json")
    verify_checker(checker, "cuda", manifest["native_extension"])
    exact = load(checker / "manifest.json")
    save(checker / "manifest.json", exact | {"fallback": "unverified"})
    expected_failure(verify_checker, checker, "cuda", exact["native_extension"], match="fallback")
    save(checker / "manifest.json", exact)
    saved_trace = (checker / "trace.json").read_bytes()
    trace = json.loads(saved_trace)
    name = "reduce_rows_fp32_left_fold"
    for event in trace["traceEvents"]:
        if event.get("cat") == "kernel" and name in event["name"]:
            event["args"]["stream"] = -42
    save(checker / "trace.json", trace)
    exact["kernels"][name][0]["stream"] = -42
    save(checker / "manifest.json", exact | {"execution_trace_sha256": sha(checker / "trace.json")})
    expected_failure(
        verify_checker, checker, "cuda", exact["native_extension"], match="different streams"
    )
    (checker / "trace.json").write_bytes(saved_trace)
    save(checker / "manifest.json", manifest)
    print("historical evidence read: SM86 PLE/HC/gated and offline gfx950 fold")


def local_regressions(out, publication):
    xml = out / "negative.xml"
    xml.write_text(
        '<testsuite><testcase classname="tests.test_rehearsal.Group" name="test_x" '
        'file="tests/test_rehearsal.py"><skipped/></testcase></testsuite>'
    )
    node = ["tests/test_rehearsal.py::Group::test_x"]
    expected_failure(junit, xml, node, match="failed/skipped")
    expected_failure(
        junit, xml, node + ["tests/test_rehearsal.py::test_missing"], match="unexpected JUnit node"
    )
    context = out / "context-check"
    staged = context / "tools"
    shutil.copytree(
        HERE, staged, ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache")
    )
    lock = {
        path.relative_to(context).as_posix(): sha(path)
        for path in staged.rglob("*")
        if path.is_file()
    }
    identity = {"base_images": BASE_IMAGES, "sources": SOURCES, "files": lock}
    save(context / "context.json", identity)
    check_context(context)
    (staged / "platform_check.py").write_text("# different tool\n")
    lock["tools/platform_check.py"] = sha(staged / "platform_check.py")
    save(context / "context.json", identity)
    expected_failure(check_context, context, match="executing tool differs from context")

    inputs = context / "inputs"
    inputs.mkdir()
    for name in ("qw4-12-target-gate.sh", "qw4-12-target-trace.py"):
        shutil.copy2(publication / name, inputs)
    original = sha(inputs / "qw4-12-target-gate.sh")
    prepare_hc_gfx950(inputs)
    overlay = inputs / "qw4-12-gfx950/qw4-12-target-gate.sh"
    subprocess.run(["bash", "-n", overlay], check=True)
    code = overlay.read_text().split('| tee "$out/target.txt"\n', 1)[1].split("\nPY\n", 1)[0]
    compile(code, str(overlay), "exec")
    require(original == sha(inputs / "qw4-12-target-gate.sh"), "frozen gate was modified")
    asic = {"vendor_id": "0x1002", "device_id": "0x75a0", "target_graphics_version": "gfx950"}

    def inventory(devices):
        return json.dumps({"gpu_data": [{"asic": device} for device in devices]})

    generic = "AMD Radeon Graphics"
    require(amd_sku(inventory([asic]), generic) == "MI350X", "valid MI350X rejected")
    require(amd_sku(inventory([asic]), "gfx950") == "MI350X", "ASIC-only name rejected")
    expected_failure(amd_sku, inventory([asic]), "MI355X", match="expected the MI350X PCI")
    for wrong in (asic | {"device_id": "0x75ff"}, asic | {"target_graphics_version": "gfx942"}):
        expected_failure(amd_sku, inventory([wrong]), generic, match="expected the MI350X PCI")
    expected_failure(amd_sku, inventory([asic, asic]), generic, match="expected one device")

    fixture = out / "resume"
    good = fixture / "1" / "benchmark"
    good.mkdir(parents=True)
    identity = {"row": "10", "platform": "sm90", "source": SOURCES["10"][0], "image": IMAGE}
    save(good.parent / "identity.json", identity)
    save(good / "benchmark.json", {"test_fixture": True})
    receipt(good, identity, "benchmark")
    damaged = fixture / "2"
    damaged.mkdir()
    (damaged / "identity.json").write_text('{"row":')
    require(
        resume_phases(fixture, fixture / "3", identity) == {"benchmark": good},
        "valid phase not reused",
    )
    require(
        not resume_phases(fixture, fixture / "2", identity | {"source": "wrong"}),
        "wrong source reused",
    )
    (good / "benchmark.json").write_text("tampered")
    require(not resume_phases(fixture, fixture / "2", identity), "tampered evidence reused")

    lower = fixture / "1" / "lowering"
    lower.mkdir()
    identity["row"] = "15"
    save(lower.parent / "identity.json", identity)
    save(lower / "jit-index.json", {"test": {"jit/hash/test.ptx": "obsolete"}})
    (lower / "native.sass").write_text("synthetic")
    receipt(lower, identity, "lowering")
    require(
        "lowering" not in resume_phases(fixture, fixture / "3", identity),
        "orphaned lowering reused",
    )

    label = "10/100-aaaaaaaa"
    attempt = out / label
    attempt.mkdir(parents=True)
    args = SimpleNamespace(batch=BATCH, platform="sm90", row=["10"], image=IMAGE, partial=True)
    status = {
        "state": "failed",
        "batch": BATCH,
        "platform": "sm90",
        "row": "10",
        "image": "elsewhere",
    }
    save(attempt / "status.json", status)
    bundle = {
        "attempts": [label],
        "members": {f"{label}/status.json": "fixture"},
        "scope": scope(args, [label]),
    }
    expected_failure(verify_tree, out, args, bundle, match="wrong attempt identity")
    save(attempt / "status.json", status | {"image": IMAGE})
    (attempt / "identity.json").write_text('{"batch":')
    verify_tree(out, args, bundle)

    profiler = out / "trace-fixtures"
    profiler.mkdir()
    for name, contents in {
        "vjp-kernels.csv": "Start (ns),Duration (ns),CorrId,Strm,Name\n"
        "1,16,4,7,reduce_rows_fp32_left_fold_kernel\n"
        "25,18,6,7,reduce_rows_fp32_left_fold_kernel\n",
        "vjp-ranges.csv": "Start (ns),End (ns),Name,PID,NameTree\n"
        "0,19,:qw4-fold-warmup,7,:qw4-fold-warmup\n"
        "20,45,:qw4-fold-timed,7,:qw4-fold-timed\n",
        "vjp-apis.csv": "Name,CorrID,Start (ns),Pid\n"
        "cudaLaunchKernel,4,0,7\ncudaLaunchKernel,6,24,7\n",
        "1_kernel_trace.csv": "Kernel_Name,Correlation_Id,Start_Timestamp,End_Timestamp,Stream_Id\n"
        "_rmsnorm_gated_dw_fold,4,5,15,7\n_rmsnorm_gated_dw_fold,6,25,29,7\n",
        "1_hip_api_trace.csv": "Function,Correlation_Id,Start_Timestamp,Process_Id\n"
        "hipModuleLaunchKernel,4,4,7\nhipModuleLaunchKernel,6,24,7\n",
        "1_marker_api_trace.csv": "Function,Start_Timestamp,End_Timestamp,Process_Id\n"
        "qw4-fold-warmup,0,19,7\nqw4-fold-timed,20,45,7\n",
    }.items():
        (profiler / name).write_text(contents)
    for platform in ("sm90", "gfx950"):
        profiled_folds(profiler, platform)
        summary = load(profiler / "vjp-fold.json")
        require(
            summary["launch_count"] == 2 and len(summary["records"]) == 2,
            "fixture launch count differs",
        )
        shutil.copy2(profiler / "vjp-fold.json", profiler / f"{platform}-summary.json")
    (profiler / "vjp-ranges.csv").write_text(
        "Start (ns),End (ns),Name,NameTree\n0,44,:qw4-fold-warmup,:qw4-fold-warmup\n"
        "45,80,:qw4-fold-timed,:qw4-fold-timed\n"
    )
    expected_failure(profiled_folds, profiler, "sm90", match="one device fold in qw4-fold-warmup")
    (profiler / "1_hip_api_trace.csv").write_text(
        "Function,Correlation_Id,Start_Timestamp,Process_Id\n"
        "hipModuleLaunchKernel,4,4,7\nhipModuleLaunchKernel,6,8,7\n"
    )
    expected_failure(
        profiled_folds, profiler, "gfx950", match="correlated API launch in qw4-fold-timed"
    )
    (profiler / "1_hip_api_trace.csv").write_text(
        "Function,Correlation_Id,Start_Timestamp,Process_Id\nhipModuleLaunchKernel,4,4,7\n"
    )
    expected_failure(profiled_folds, profiler, "gfx950", match="missing HIP launch association")
    print("context, hardware identity, resume, archive and profiler checks passed")


def rehearsal(out, root):
    work = Work(root / "source/10", out / "negative-command", cpu=True)
    try:
        work.py("-c", "raise SystemExit(23)")
    except subprocess.CalledProcessError as exc:
        require(exc.returncode == 23, "unexpected exit code")
        print("nonzero command propagated")
    else:
        raise ValueError("child failure hidden")

    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
    }
    common = ["--platform", "sm90", "--image", IMAGE, "--batch", BATCH]
    run_out = out / "failed-run"
    cmd = [
        sys.executable,
        "-B",
        str(HERE / "run.py"),
        "run",
        "--root",
        str(root),
        "--out",
        str(run_out),
        "--row",
        "10",
        "--row",
        "12",
        "--phase",
        "gate",
        *common,
    ]
    result = subprocess.run(cmd, env=env, check=False)
    require(
        result.returncode == 1
        and all(list((run_out / "sm90" / row).glob("*/status.json")) for row in ("10", "12")),
        "independent row failure behavior changed",
    )
    (status,) = (run_out / "sm90/10").glob("*/status.json")
    require(
        load(status)["state"] == "failed"
        and any(
            "exactly one visible GPU required" in log.read_text()
            for log in status.parent.glob("preflight/*.log")
        ),
        "CPU run did not fail closed for missing device",
    )
    result = subprocess.run(
        cmd[: cmd.index("--out") + 1]
        + [str(out / "fail-fast")]
        + cmd[cmd.index("--out") + 2 :]
        + ["--fail-fast", "--resume"],
        env=env,
        check=False,
    )
    require(
        result.returncode == 1 and not (out / "fail-fast/sm90/12").exists(),
        "fail-fast selection changed",
    )

    replay = status.parent / "historical-rehearsal"
    replay.mkdir()
    for name in ("sm86-hc", "gfx950-offline"):
        shutil.copytree(out / name, replay / name)
    shutil.copy2(out / "sm86-ple-review.json", replay)
    archive = out / "failure.tar"
    base = [sys.executable, "-B", str(HERE / "evidence.py")]
    opts = ["--archive", str(archive), "--row", "10", *common]

    def run_evidence(mode, extra, expected, match=None):
        result = subprocess.run(
            [*base, mode, *opts, *extra], capture_output=True, text=True, check=False
        )
        print((result.stdout or result.stderr).strip().splitlines()[-1])
        require(
            result.returncode == expected and (match is None or match in result.stderr),
            "unexpected evidence result",
        )

    run_evidence("pack", ["--out", str(run_out)], 1, "missing completed attempt")
    run_evidence("pack", ["--out", str(run_out), "--partial"], 0)
    run_evidence("verify", ["--partial", "--extract", str(out / "verified-failure")], 0)
    run_evidence("verify", ["--partial", "--batch", "other-batch"], 1, "wrong attempt identity")
    with tarfile.open(archive, "r:") as original, tarfile.open(out / "missing.tar", "w") as damaged:
        for member in original:
            if not member.name.endswith("status.json"):
                damaged.addfile(member, original.extractfile(member))
    for name, message in (
        ("missing.tar", "missing listed members"),
        ("empty.tar", "missing valid evidence manifest"),
    ):
        invalid = out / name
        if name == "empty.tar":
            with tarfile.open(invalid, "w"):
                pass
        invalid.with_suffix(".tar.sha256").write_text(f"{sha(invalid)}  {name}\n")
        run_evidence("verify", ["--partial", "--archive", str(invalid)], 1, message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "publication"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--historical-10", type=Path)
    args = parser.parse_args()
    if (args.root is None) != (args.historical_10 is None):
        parser.error("provide both --root and --historical-10 for the full rehearsal")
    args.out.mkdir(parents=True)
    local_regressions(args.out, args.publication)
    if args.root is not None:
        historic(args.out, args.publication, args.historical_10)
        rehearsal(args.out.resolve(), args.root.resolve())
