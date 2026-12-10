"""Expand the fixed qualification scope into exact pytest IDs."""

from pathlib import Path
from xml.etree import ElementTree

from common import (
    FOLD_WITNESS,
    NATIVE_FOLD,
    NORM,
    NORM_FILTER,
    PLAIN_DISPATCH,
    node_output,
    require,
)

HC = "tests/models/qwen4/test_hc_combine_norm.py"
PLE = "tests/models/qwen4/test_ple_ngram_hash.py"
MODEL = "tests/models/qwen4/test_gdn_gated_norm.py"
PRE = "tests/models/qwen4/test_gdn_preprocessing.py"
GATES = "tests/ops/linear_attn/test_gdn_gates.py"
GATED = "tests/ops/linear_attn/test_gdn_gated_rmsnorm.py"
BIND = "tests/backends/cuda/test_gated_rmsnorm_binding.py"
CPU15 = (
    "tests/reference/test_qwen4_gated_rmsnorm_gold.py",
    "tests/validation/operators/test_operator_inputs.py",
    "tests/validation/operators/test_op_checks.py",
    "tests/validation/operators/test_gated_rmsnorm_probe.py",
)
RUNTIME = ("tests/runtime/test_dispatch.py", "tests/runtime/test_kernel_registry.py")
PYTEST = ("-q", "-p", "no:cacheprovider", "-o", "junit_family=xunit1")


def groups(work, row, target):
    def collect(*args):
        ids = node_output(work.py("-m", "pytest", *PYTEST, "--collect-only", *args).stdout)
        require(ids and len(ids) == len(set(ids)), f"empty or duplicate collection: {args}")
        return ids

    def norm(which):
        result = [
            n for n in collect(NORM, "-k", NORM_FILTER) if n.endswith((f"-{which}]", f"[{which}]"))
        ]
        require(len(result) == 15, f"norm {which} must have 15 nodes")
        return result

    if row == "10":
        cpu = target == "cpu"
        return {"test": collect(PLE, "-k", "not cuda" if cpu else "cuda")}

    if row == "12":
        hc = collect(HC)
        if target == "cpu":
            release = work.source.parent.parent / "inputs/qw4-12-release"
            cases = ElementTree.parse(release / "cpu-targeted.xml").iter("testcase")
            passed = [
                c.get("classname").replace(".", "/") + ".py::" + c.get("name")
                for c in cases
                if all(c.find(tag) is None for tag in ("skipped", "error", "failure"))
            ]
            require(len(passed) == 85, "CPU release matrix changed")
            return {"test": [f"{HC}::test_fused_provider_requires_a_gpu", *passed]}
        ws1 = norm("triton") + [FOLD_WITNESS]
        if target == "sm90":
            ws1 += collect(NATIVE_FOLD)
        require(
            len(hc) == 82 and len(ws1) == (31 if target == "sm90" else 16),
            "QW4-12 gate coverage changed",
        )
        return {"hc": hc, "ws1": ws1}

    cpu = target == "cpu"
    device = {"cpu": "cpu", "sm90": "cuda", "gfx950": "hip"}[target]
    normal = collect(MODEL, GATED)
    test = []
    for node in normal:
        params = node.partition("[")[2].rstrip("]").split("-")
        if set(params) & ({"cpu", "cuda", "hip"} - {"cpu", device}):
            continue
        if "::test_rocm_gated_fold_matches_explicit_fp32_reduction" in node and target != "gfx950":
            continue
        test.append(node)
    test += collect(*CPU15, *RUNTIME)
    test.append(FOLD_WITNESS)
    if cpu:
        return {"test": test}
    test += [n for n in collect(GATES, PRE) if not n.endswith("[noncurrent]")]
    test += norm("triton")
    if target == "sm90":
        test += collect(BIND, NATIVE_FOLD)
        test += norm("cuda")
        test += collect(f"{NORM}::test_cuda_rms_norm_masked_dw_layout_invariance")
    return {"test": test, "plain-dispatch": [PLAIN_DISPATCH]}


def lock_path(root, row, target, group):
    return Path(root) / "tools" / "nodes" / f"{row}-{target}-{group}.txt"
