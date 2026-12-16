"""Frozen inputs and evidence checks shared by preparation, runner and recovery."""

import hashlib
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

REPOSITORY = "https://github.com/hongleng/RL-Kernel.git"
SOURCES = {
    "10": (
        "27eb25c1f3268a93dcc04408565d773debd5ec4c",
        "e1bc08e36b66bb6c202cbe7f6a16cd0db7b9081f",
        "d7e46516f00d5c43d8e6499bdee60924c8ff6963",
        "feat/rfc923-qw4-10-ple-hash",
    ),
    "12": (
        "db91d6d894eb255a61923ea1daff247908f9545a",
        "e1bc08e36b66bb6c202cbe7f6a16cd0db7b9081f",
        "8c02cc88f5538cea7524e64344bb14efc0c3b687",
        "feat/rfc923-qw4-12-hc-combine-norm",
    ),
    "15": (
        "9aa341ecc3fa30825950cc879c9ff1fcfe64e80f",
        "c7094a66187455b1e4bae61d20cdd701f31120d8",
        "bc40607fe73b2d1dd7c0749a49f1e055a6aa884b",
        "feat/rfc923-qw4-15-gdn-gated-norm",
    ),
}
BASE_IMAGES = {
    "sm90": "docker.io/pytorch/pytorch@"
    "sha256:ecf410deda7667de18e6cf3d98ee639d848dc83d5ae7dc1419a758155fa16ccd",
    "gfx950": "docker.io/rocm/pytorch@"
    "sha256:a68ea05633759a7e33b7542321fc9df542bfe8f93e33bddc499099e20bd2b1c3",
}
CASES = tuple(f"{dtype}-t{tokens}" for dtype in ("fp32", "bf16") for tokens in (5, 257))
SO_SYMBOLS = ("reduce_rows_fp32_left_fold", "rmsnorm_gated_forward", "rmsnorm_gated_backward_dx")
FOLD_WITNESS = (
    "tests/ops/autograd/test_vjp_fp32.py::test_reduce_rows_fp32_pins_non_associative_order"
)
NATIVE_FOLD = (
    "tests/ops/autograd/test_vjp_fp32.py::"
    "test_cuda_reduce_rows_fp32_is_bitwise_equal_to_original_row_loop"
)
NORM = "tests/ops/norm/test_rms_norm.py"
PLAIN_DISPATCH = f"{NORM}::test_registry_dispatches_rms_norm"
NORM_FILTER = (
    "matches_native_forward_and_backward or deterministic_repeat or forward_dx_layout_invariance"
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return Path(path).read_text().splitlines()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    temporary = path.with_name(f".qw4-{uuid4().hex}.tmp")
    stream = temporary.open("x")
    try:
        with stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def manifest(row):
    return f"qw4-{row}-{'freeze' if row == '15' else 'release'}"


def sums(path, root):
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", str(path)], cwd=root, check=True)


def check_source(root, inputs, row, binary=None):
    head, _, tree, _ = SOURCES[row]
    require(
        (git(root, "rev-parse", "HEAD"), git(root, "rev-parse", "HEAD^{tree}")) == (head, tree),
        f"{row}: candidate commit/tree changed",
    )
    status = git(root, "status", "--porcelain=v1", "--untracked-files=all", "--ignored")
    require(status in ("", f"!! {binary}" if binary else ""), f"{row}: dirty candidate: {status}")
    release = inputs / manifest(row)
    names = (
        ("candidate.sha256", "source-dependencies.sha256") if row == "15" else ("sources.sha256",)
    )
    for name in names:
        sums(release / name, root)


def node_output(text):
    return [line for line in text.splitlines() if line.startswith("tests/") and "::" in line]


def junit(path, expected):
    cases = list(ElementTree.parse(path).iter("testcase"))

    def xunit_key(node):
        path, *parts = node.split("::")
        return (".".join([path.removesuffix(".py").replace("/", "."), *parts[:-1]]), parts[-1])

    actual = [(case.get("classname"), case.get("name")) for case in cases]
    require(
        actual == [xunit_key(node) for node in expected] and actual,
        f"{path}: unexpected JUnit node IDs or order",
    )
    require(
        all(
            case.get("file", node.split("::")[0]) == node.split("::")[0]
            for case, node in zip(cases, expected, strict=True)
        ),
        f"{path}: unexpected JUnit file",
    )
    bad = [
        case.get("name")
        for case in cases
        if any(case.find(tag) is not None for tag in ("skipped", "error", "failure"))
    ]
    require(not bad, f"{path}: failed/skipped nodes: {bad}")


def trace_kernels(path):
    events = load(path)["traceEvents"]
    return [event for event in events if event.get("cat") == "kernel"]
