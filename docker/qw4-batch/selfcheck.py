"""Exercise evidence failures and replay historical trace/IR without a GPU."""

import argparse
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

from common import SOURCES, junit, load, require, save, sha
from review import hc, ple, profiled_folds
from run import Work, receipt, resume_phases, verify_checker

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
    print("historical evidence read: SM86 PLE/HC/gated and offline gfx950 fold")


def rehearsal(out, root):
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
    work = Work(root / "source/10", out / "negative-command", cpu=True)
    try:
        work.py("-c", "raise SystemExit(23)")
    except subprocess.CalledProcessError as exc:
        require(exc.returncode == 23, "unexpected exit code")
        print("nonzero command propagated")
    else:
        raise ValueError("child failure hidden")

    fixture = out / "resume"
    good = fixture / "1" / "benchmark"
    good.mkdir(parents=True)
    identity = {"row": "10", "platform": "sm90", "source": SOURCES["10"][0], "image": IMAGE}
    save(good.parent / "identity.json", identity)
    save(good / "benchmark.json", {"test_fixture": True})
    receipt(good, identity, "benchmark")
    require(
        resume_phases(fixture, fixture / "2", identity) == {"benchmark": good},
        "valid phase not reused",
    )
    require(
        not resume_phases(fixture, fixture / "2", identity | {"source": "wrong"}),
        "wrong source reused",
    )
    (good / "benchmark.json").write_text("tampered")
    require(not resume_phases(fixture, fixture / "2", identity), "tampered evidence reused")

    profiler = out / "trace-fixtures"
    profiler.mkdir()
    for name, contents in {
        "vjp-kernels.csv": "Start (ns),Duration (ns),CorrId,Strm,Name\n"
        "0,16,4,7,reduce_rows_fp32_left_fold_kernel\n"
        "25,18,6,7,reduce_rows_fp32_left_fold_kernel\n",
        "1_kernel_trace.csv": "Kernel_Name,Correlation_Id,Start_Timestamp,End_Timestamp,Stream_Id\n"
        "_rmsnorm_gated_dw_fold,4,5,15,7\n_rmsnorm_gated_dw_fold,6,16,29,7\n",
        "1_hip_api_trace.csv": "Function,Correlation_Id\n"
        "hipModuleLaunchKernel,4\nhipModuleLaunchKernel,6\n",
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
    (profiler / "1_hip_api_trace.csv").write_text(
        "Function,Correlation_Id\nhipModuleLaunchKernel,4\n"
    )
    expected_failure(profiled_folds, profiler, "gfx950", match="missing HIP launch association")
    print("resume and profiler parser exercised with synthetic fixtures")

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
    for name in ("root", "out", "publication", "historical-10"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    historic(args.out, args.publication, args.historical_10)
    rehearsal(args.out.resolve(), args.root.resolve())
