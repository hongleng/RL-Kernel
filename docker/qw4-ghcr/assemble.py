"""Reconstruct and check the exact Session B BuildKit path context."""

import argparse
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "qw4-batch"
sys.path.insert(0, str(TOOLS))

from common import REPOSITORY, SOURCES, check_source, git, require, sha  # noqa: E402
from prepare import checkout  # noqa: E402
from run import check_context  # noqa: E402


def assemble(out, cache):
    require(
        sha(HERE / "context.json") == "1df315a321fb297f5afcac42f96f33400a9f7a58359c435a2cdb9f6373638004",
        "QW4 context lock differs",
    )
    out.mkdir(parents=True)
    for name in ("context.json", "fork-refs.txt"):
        shutil.copy2(HERE / name, out)
    shutil.copy2(TOOLS / "Dockerfile", out)
    shutil.copytree(TOOLS, out / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE / "inputs", out / "inputs")
    check_context(out)
    for row, (head, _, _, _) in SOURCES.items():
        source = out / "source" / row
        checkout(cache, source, head)
        check_source(source, out / "inputs", row)
        print(f"QW4-{row} {head}", flush=True)
    baseline = out / "base" / "15"
    base = SOURCES["15"][1]
    checkout(cache, baseline, base)
    require(
        git(baseline, "rev-parse", "HEAD") == base
        and git(baseline, "rev-parse", "HEAD^{tree}") == "840e70930ffcba43c99699a40bdde46260264284"
        and not git(baseline, "status", "--porcelain=v1", "--ignored"),
        "QW4-15 baseline differs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-object-cache", type=Path)
    args = parser.parse_args()
    assemble(args.out.resolve(), args.local_object_cache.resolve() if args.local_object_cache else REPOSITORY)
