"""Pack and verify row-scoped qualification evidence without build or JIT caches."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile

from common import BASE_IMAGES, SOURCES, load, require, save, sha
from run import PHASES, files_in, required_artifacts, row_lock


def check_id(identity, args, row):
    require(
        identity["batch"] == args.batch
        and identity["platform"] == args.platform
        and identity["row"] == row
        and identity["image"] == args.image
        and identity["source"] == SOURCES[row][0]
        and identity["base"] == SOURCES[row][1]
        and identity["base_image"] == BASE_IMAGES[args.platform],
        f"wrong identity for QW4-{row}",
    )


def selected(root, args):
    attempts = {}
    for row in args.row:
        directory = root / args.platform / row
        for attempt in sorted(directory.iterdir()):
            path = attempt / "status.json"
            if not path.is_file():
                continue
            status = load(path)
            identity = status.get("identity", status)
            if identity.get("batch") == args.batch and identity.get("image") == args.image:
                attempts[f"{row}/{attempt.name}"] = status
    return attempts


def scope(args, attempts):
    return {
        "schema": 1,
        "batch": args.batch,
        "platform": args.platform,
        "image": args.image,
        "rows": sorted(args.row),
        "partial": args.partial,
        "attempts": sorted(attempts),
    }


def verify_tree(root, args, manifest):
    files = manifest["members"]
    require(files, "empty evidence")
    attempts = {}
    for label in manifest["attempts"]:
        row, attempt = label.split("/")
        require(
            row in args.row and re.fullmatch(r"\d+-[a-f0-9]{8}", attempt), f"bad attempt {label}"
        )
        status = load(root / label / "status.json")
        identity = status.get("identity", status)
        require(
            (
                identity.get("batch"),
                identity.get("platform"),
                identity.get("row"),
                identity.get("image"),
            )
            == (args.batch, args.platform, row, args.image),
            f"wrong attempt identity: {label}",
        )
        id_path = root / label / "identity.json"
        if id_path.is_file():
            try:
                observed = load(id_path)
                require(isinstance(observed, dict), "attempt identity must be a JSON object")
            except (ValueError, OSError) as exc:
                require(
                    status["state"] in {"running", "failed"},
                    f"invalid identity in recorded attempt {label}: {exc}",
                )
            else:
                check_id(observed, args, row)
                require(
                    "identity" not in status or status["identity"] == observed,
                    f"wrong status identity: {label}",
                )
                # An interrupted attempt can have committed its identity before copying context.
                context = root / label / "context.json"
                require(
                    (not context.exists() and status["state"] in {"running", "failed"})
                    or sha(context) == observed["context"],
                    f"wrong context snapshot: {label}",
                )
        attempts[label] = status
    require(manifest["scope"] == scope(args, attempts), "wrong bundle scope")
    require(
        set(args.row) == {label.partition("/")[0] for label in attempts},
        "missing selected row attempts",
    )
    require(
        all(any(name.startswith(label + "/") for label in attempts) for name in files),
        "bundle has members outside declared attempts",
    )
    for row in args.row:
        successes = [
            label
            for label, status in attempts.items()
            if label.startswith(row + "/")
            and status["state"] == "execution_complete_review_pending"
        ]
        require(
            args.partial or successes,
            f"QW4-{row}: missing completed attempt; use --partial for diagnostics",
        )
        for label in successes:
            status = attempts[label]
            identity = status["identity"]
            check_id(identity, args, row)
            require((root / label / "identity.json").is_file(), "missing runtime identity")
            for name in ("runtime.json", "canary.json", "commands.jsonl"):
                require(f"{label}/preflight/{name}" in files, f"missing preflight {name}")
            require(
                load(root / label / "preflight/runtime.json") == identity["runtime"],
                "preflight runtime identity differs",
            )
            if native := identity["runtime"].get("native"):
                prefix = f"{label}/preflight"
                require(
                    files.get(f"{prefix}/{Path(native['path']).name}") == native["sha256"],
                    "missing or wrong actual SO",
                )
                for name in (
                    "extension-build.json",
                    "extension-build.log",
                    "extension-elf.txt",
                    "extension-ldd.txt",
                ):
                    require(f"{prefix}/{name}" in files, f"missing native receipt {name}")
            require(
                set(status["phases"]) == set(PHASES[row]), "completed attempt has missing phases"
            )
            for phase, ref in status["phases"].items():
                author, dirname = ref.split("/")
                phase_path = f"{row}/{ref}"
                require(
                    f"{row}/{author}" in attempts and dirname == phase, "invalid phase reference"
                )
                record = load(root / phase_path / "receipt.json")
                require(
                    record["phase"] == phase and record["identity"] == identity,
                    "wrong phase identity",
                )
                required_artifacts(row, phase, root / phase_path, args.platform)
                prefix = phase_path + "/"
                actual = {
                    key[len(prefix) :]: value
                    for key, value in files.items()
                    if key.startswith(prefix) and key != prefix + "receipt.json"
                }
                require(
                    record["files"] == actual and actual, f"phase receipt mismatch: {phase_path}"
                )

            if row == "15":
                lower = f"{row}/{status['phases']['lowering']}"
                index = load(root / lower / "jit-index.json")
                stages = {"test"} if args.platform == "sm90" else {"test", "replay"}
                require(set(index) == stages, "JIT lowering references missing stages")
                for stage, retained in index.items():
                    prefix = f"{row}/{status['phases'][stage]}/"
                    expected = {
                        name[len(prefix) :]: digest
                        for name, digest in files.items()
                        if name.startswith(prefix + "jit/")
                    }
                    require(retained and retained == expected, "JIT artifact reference differs")


def pack(args):
    root = args.out.resolve()
    archive = args.archive.resolve()
    require(not archive.is_relative_to(root), "place the archive outside the run tree")
    require(
        not archive.exists() and not archive.with_suffix(archive.suffix + ".sha256").exists(),
        "archive or checksum already exists",
    )
    with ExitStack() as stack:
        for row in sorted(args.row):
            require((root / args.platform / row).is_dir(), f"missing row {row}")
            stack.enter_context(row_lock(root / args.platform / row))
        attempts = selected(root, args)
        paths = {}
        for label in attempts:
            attempt = root / args.platform / label
            for path in files_in(attempt):
                paths[str(path.relative_to(root / args.platform))] = path
            for phase in PHASES[label.split("/")[0]]:
                path = attempt / phase / "receipt.json"
                if path.is_file() and not path.is_symlink():
                    paths[str(path.relative_to(root / args.platform))] = path
        bundle = {
            "scope": scope(args, attempts),
            "attempts": sorted(attempts),
            "members": {name: sha(path) for name, path in paths.items()},
        }
        verify_tree(root / args.platform, args, bundle)
        with tempfile.TemporaryDirectory(prefix=".qw4-", dir=archive.parent) as temp:
            temp = Path(temp)
            save(temp / "manifest.json", bundle)
            tmp_archive = temp / "bundle.tar"
            with tarfile.open(tmp_archive, "w") as tar:
                tar.add(temp / "manifest.json", arcname="manifest.json", recursive=False)
                for name, path in sorted(paths.items()):
                    tar.add(path, arcname=name, recursive=False)
            digest = sha(tmp_archive)
            tmp_archive.rename(archive)
            archive.with_suffix(archive.suffix + ".sha256").write_text(
                f"{digest}  {archive.name}\n"
            )
        print(f"{len(paths)} members, {archive.stat().st_size} bytes, sha256 {digest}")


def verify(args):
    path = args.archive.resolve()
    digest = path.with_suffix(path.suffix + ".sha256").read_text().split()[0]
    require(sha(path) == digest, "archive checksum differs")
    dest = args.extract.resolve() if args.extract else None
    if dest:
        require(not dest.exists(), "extraction destination exists")
    with tempfile.TemporaryDirectory(
        prefix=".qw4-", dir=dest.parent if dest else None
    ) as directory:
        root = Path(directory) / "verified"
        root.mkdir()
        with tarfile.open(path, "r:") as tar:
            header = tar.next()
            require(
                header
                and header.name == "manifest.json"
                and header.isfile()
                and 0 < header.size < 16 * 2**20,
                "missing valid evidence manifest",
            )
            with tar.extractfile(header) as stream:
                bundle = json.load(stream)
            expected = bundle["members"]
            observed = set()
            while member := tar.next():
                name = member.name
                member_path = PurePosixPath(name)
                require(
                    member.isfile()
                    and not member_path.is_absolute()
                    and ".." not in member_path.parts
                    and str(member_path) == name
                    and all(32 <= ord(c) < 127 for c in name)
                    and name in expected
                    and name not in observed,
                    f"invalid archive member {name!r}",
                )
                dest_file = root / name
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as stream, dest_file.open("xb") as target:
                    shutil.copyfileobj(stream, target)
                require(sha(dest_file) == expected[name], f"member checksum differs: {name}")
                observed.add(name)
            require(
                observed and observed == set(expected), "empty archive or missing listed members"
            )
        verify_tree(root, args, bundle)
        if dest:
            save(root / "manifest.json", bundle)
            root.rename(dest)
        print(
            f"verified {len(observed)} members for {args.batch} "
            f"{args.platform} {','.join(args.row)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "verify"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--platform", choices=BASE_IMAGES, required=True)
    parser.add_argument("--row", choices=SOURCES, action="append", required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    require(len(set(args.row)) == len(args.row), "duplicate row option")
    require(
        re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", args.image),
        "immutable image reference required",
    )
    if args.mode == "pack":
        require(args.out and not args.extract, "pack requires --out")
        pack(args)
    else:
        require(not args.out, "verify uses --archive and optionally --extract")
        verify(args)
