"""Create a clean Docker context from the verified fork object cache and release manifests."""

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from common import (
    BASE_IMAGES,
    CASES,
    REPOSITORY,
    SOURCES,
    check_source,
    git,
    manifest,
    require,
    save,
    sha,
    sums,
)

HERE = Path(__file__).resolve().parent


def prepare_hc_gfx950(inputs):
    """Stage a separate hardware-only overlay of the hash-verified gate."""
    gate = inputs / "qw4-12-target-gate.sh"
    trace = inputs / "qw4-12-target-trace.py"
    source = gate.read_text()
    command = 'python - "$target" <<\'PY\' | tee "$out/target.txt"'
    name_check = '    assert "MI350X" in device.name or "MI355X" in device.name\n'
    require(source.count(command) == source.count(name_check) == 1, "unknown QW4-12 gate")
    source = source.replace(command, command.replace('"$target"', '"$target" "$gate"'))
    source = source.replace(
        name_check,
        """    import subprocess

    sys.path.insert(0, str(Path(sys.argv[2]).parents[1] / "tools"))
    from common import require
    from platform_check import amd_sku

    require(triton_target.warp_size == 64, "gfx950 wave64 required")
    require(not os.environ.get("HSA_OVERRIDE_GFX_VERSION"), "gfx950 arch override forbidden")
    inventory = subprocess.check_output(["amd-smi", "static", "--asic", "--json"], text=True)
    print("ASIC inventory", inventory, flush=True)
    print("Verified SKU", amd_sku(inventory, device.name), flush=True)
""",
    )
    overlay = inputs / "qw4-12-gfx950"
    overlay.mkdir()
    (overlay / gate.name).write_text(source)
    shutil.copy2(trace, overlay)


def checkout(cache, root, head):
    root.mkdir(parents=True)
    git(root, "init", "-q", "--template=")
    git(
        root,
        "-c",
        "fetch.writeCommitGraph=false",
        "fetch",
        "--no-tags",
        "--no-write-fetch-head",
        "--depth=1",
        str(cache),
        head,
    )
    git(root, "-c", "core.autocrlf=false", "checkout", "--detach", "--quiet", head)
    git(root, "remote", "add", "origin", REPOSITORY)
    git(root, "config", "core.filemode", "true")


def prepare(cache, publication, out, ref_receipt):
    refs = (
        ref_receipt.read_text().strip()
        if ref_receipt
        else git(
            cache, "ls-remote", REPOSITORY, *(f"refs/heads/{row[3]}" for row in SOURCES.values())
        )
    )
    require(
        dict(line.split()[::-1] for line in refs.splitlines())
        == {f"refs/heads/{ref}": head for head, _, _, ref in SOURCES.values()},
        "fork refs differ",
    )
    out.mkdir(parents=True)
    (out / "fork-refs.txt").write_text(refs + "\n")
    inputs = out / "inputs"
    inputs.mkdir()
    shutil.copy2(HERE / "Dockerfile", out)
    shutil.copytree(
        HERE,
        out / "tools",
        ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache"),
    )
    for name in ("qw4-12-target-gate.sh", "qw4-12-target-trace.py"):
        shutil.copy2(publication / name, inputs)

    for row, (head, base, tree, _) in SOURCES.items():
        git(cache, "merge-base", "--is-ancestor", base, head)
        release = publication / manifest(row)
        target = inputs / release.name
        if row == "15":
            sums(release / "package.sha256", release)
            binding = json.loads((release / "commit-binding.json").read_text())
            require(
                (binding["head"], binding["base"], binding["tree"]) == (head, base, tree),
                "wrong freeze",
            )
            target.mkdir()
            for name in (
                "base.sha",
                "commit-binding.json",
                "candidate.sha256",
                "source-dependencies.sha256",
                "evidence-contents.sha256",
                "package.sha256",
            ):
                shutil.copy2(release / name, target)
            expected = dict(
                line.split(maxsplit=1)[::-1]
                for line in (release / "evidence-contents.sha256").read_text().splitlines()
            )
            fixtures = inputs / "fixtures"
            with tarfile.open(release / "local-evidence.tar.gz", "r|gz") as archive:
                wanted = {
                    f"runs/cpu-{case}/{member}": fixtures / case / target_name
                    for case in CASES
                    for member, target_name in (
                        ("fixture.pt", "fixture.pt"),
                        ("manifest.json", "input-manifest.json"),
                        ("gold.pt", "frozen-gold.pt"),
                    )
                }
                for member in archive:
                    if member.name in wanted:
                        require(member.isfile(), f"invalid fixture member {member.name}")
                        path = wanted.pop(member.name)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as src, path.open("xb") as dest:
                            shutil.copyfileobj(src, dest)
                        require(
                            sha(path) == expected[member.name], f"fixture changed: {member.name}"
                        )
                require(not wanted, f"missing fixtures: {wanted}")
            checkout(cache, out / "base" / "15", base)
        else:
            for name in ("release.sha256", "candidate.sha256", "local-evidence.sha256"):
                sums(release / name, release)
            require((release / "head.sha").read_text().strip() == head, f"{row}: wrong release")
            shutil.copytree(release, target)
            if row == "12":
                sums(target / "gate.sha256", target)
                prepare_hc_gfx950(inputs)
        require((release / "base.sha").read_text().strip() == base, f"{row}: wrong base")
        root = out / "source" / row
        checkout(cache, root, head)
        check_source(root, inputs, row)
        if row != "15":
            sums(target / "row-files.sha256", root)
    files = [p for folder in ("inputs", "tools") for p in (out / folder).rglob("*") if p.is_file()]
    files += [out / "Dockerfile", out / "fork-refs.txt"]
    save(
        out / "context.json",
        {
            "base_images": BASE_IMAGES,
            "sources": SOURCES,
            "files": {str(p.relative_to(out)): sha(p) for p in sorted(files)},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--verified-refs", type=Path, help="reuse this batch's saved git ls-remote output"
    )
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.publication.resolve(), args.out.resolve(), args.verified_refs)
