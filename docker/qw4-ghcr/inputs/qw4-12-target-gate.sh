#!/usr/bin/env bash
# Run from the QW4-12 candidate root with the target Python environment active.
set -euo pipefail

target=${1:?usage: bash qw4-12-target-gate.sh sm90|gfx950 evidence-dir candidate-manifest-dir}
out=${2:?missing evidence directory}
candidate=${3:?missing candidate manifest directory}
case "$target" in
  sm90) : "${QW4_NATIVE_SHA256:?set the SHA256 of the H100 native extension build}" ;;
  gfx950) ;;
  *) echo "expected sm90 or gfx950" >&2; exit 2 ;;
esac
: "${QW4_ENV_ID:?set the immutable image digest or environment lock identity}"
gate=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
mkdir "$out"
out=$(realpath "$out")
candidate=$(realpath "$candidate")
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export QW4_ENV_ID QW4_NATIVE_SHA256
export TRITON_CACHE_DIR="$out/triton-cache"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

(cd "$candidate" && sha256sum -c candidate.sha256) | tee "$out/source.log"
sha256sum -c "$candidate/sources.sha256" | tee -a "$out/source.log"
cp "$candidate"/{base.sha,candidate.patch,candidate.sha256,sources.sha256} "$out/"
sha256sum "$gate"/qw4-12-target-{gate.sh,trace.py} > "$out/gate.sha256"
if [[ -e .git ]]; then
  git rev-parse HEAD > "$out/checkout-head.sha"
fi
python -m torch.utils.collect_env > "$out/environment.txt"
python - "$target" <<'PY' | tee "$out/target.txt"
import hashlib
import os
from pathlib import Path
import sys
import sysconfig

import torch
import triton
from torch.profiler import ProfilerActivity, supported_activities
from triton.runtime import driver

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.model_specific.qwen4 import hc as triton_hc
from rl_engine.backends.shared.triton.norm import rmsnorm
from rl_engine.models.qwen4 import hc
from rl_engine.ops.autograd import vjp_fp32

assert torch.cuda.is_available(), "target GPU is required"
assert rmsnorm._TRITON_AVAILABLE, "Triton is required"
assert torch.cuda.device_count() == 1, "expose exactly one qualification GPU"
assert ProfilerActivity.CUDA in supported_activities(), "device Kineto tracing is required"
for module in (hc, triton_hc, rmsnorm, vjp_fp32):
    path = Path(module.__file__).resolve()
    assert path.is_relative_to(Path.cwd()), path
    print("Source", path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
device = torch.cuda.get_device_properties(0)
target = sys.argv[1]
print(device, torch.__version__, triton.__version__, flush=True)
print("Environment", os.environ["QW4_ENV_ID"], flush=True)
print("Python", sys.executable, sys.version.split()[0], sysconfig.get_config_var("SOABI"), flush=True)
print("Torch C++11 ABI", torch._C._GLIBCXX_USE_CXX11_ABI, flush=True)
print("CUDA/HIP runtime", torch.version.cuda, torch.version.hip, flush=True)
triton_target = driver.active.get_current_target()
print("Triton target", triton_target, flush=True)
if target == "sm90":
    assert torch.version.hip is None and torch.cuda.get_device_capability(0) == (9, 0)
    assert (triton_target.backend, triton_target.arch) == ("cuda", 90)
    assert "H100" in device.name
    assert _EXT_AVAILABLE and hasattr(_C, "reduce_rows_fp32_left_fold"), "H100 native left fold is required"
else:
    assert target == "gfx950" and torch.version.hip is not None
    assert (triton_target.backend, triton_target.arch) == ("hip", "gfx950")
    assert device.gcnArchName.split(":")[0] == "gfx950"
    assert "MI350X" in device.name or "MI355X" in device.name
if _C is not None:
    binary = Path(_C.__file__).resolve()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    print("Extension", binary, digest, flush=True)
else:
    print("Extension unavailable", flush=True)
if target == "sm90":
    assert digest == os.environ["QW4_NATIVE_SHA256"], "unexpected H100 extension build"
    rows = torch.tensor([[1e20], [1.0], [-1e20], [1.0]], dtype=torch.float32, device="cuda")
    direct = _C.reduce_rows_fp32_left_fold(rows)
    torch.cuda.synchronize()
    assert direct.item() == 1.0
    assert torch.equal(vjp_fp32.reduce_rows_fp32(rows), direct)
    print("Native ordered fold on device", direct.item(), flush=True)
PY

if [[ "$target" == sm90 ]]; then
  nvidia-smi > "$out/driver.txt"
else
  rocminfo > "$out/driver.txt"
fi

hc=tests/models/qwen4/test_hc_combine_norm.py
python -m pytest -q -rs -p no:cacheprovider -o junit_family=xunit1 "$hc" \
  --junitxml="$out/hc.xml" 2>&1 | tee "$out/hc.log"
norm=tests/ops/norm/test_rms_norm.py
python -m pytest -p no:cacheprovider --collect-only -q "$norm" \
  -k 'matches_native_forward_and_backward or deterministic_repeat or forward_dx_layout_invariance' \
  > "$out/norm-collection.txt"
mapfile -t nodes < <(awk '/^tests\/.*\[(.*-)?triton\]$/' "$out/norm-collection.txt")
test "${#nodes[@]}" -eq 15
vjp=tests/ops/autograd/test_vjp_fp32.py
nodes+=("$vjp::test_reduce_rows_fp32_pins_non_associative_order")
if [[ "$target" == sm90 ]]; then
  nodes+=("$vjp::test_cuda_reduce_rows_fp32_is_bitwise_equal_to_original_row_loop")
fi
python -m pytest -q -rs -p no:cacheprovider "${nodes[@]}" --junitxml="$out/ws1.xml" 2>&1 | tee "$out/ws1.log"

python - "$target" "$out" <<'PY'
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

target, out = sys.argv[1], Path(sys.argv[2])
hc = list(ET.parse(out / "hc.xml").iter("testcase"))
ws1 = list(ET.parse(out / "ws1.xml").iter("testcase"))
parity = [t for t in hc if t.get("name", "").startswith("test_hc_fused_unfused_parity")]
assert len(hc) == 82 and len(parity) == 27
assert len(ws1) == (31 if target == "sm90" else 16)
affine = [t for t in hc if t.get("name", "").startswith("test_h2048_exact_folded_affine")]
assert {t.get("name").split("[")[-1].rstrip("]") for t in affine} == {
    "cpu", "gpu-unfused", "gpu-fused",
}
assert all(t.find("skipped") is None for t in hc + ws1)
for case in affine:
    properties = {p.get("name"): p.get("value") for p in case.findall("properties/property")}
    assert float(properties["inject_folded_bf16"]) == .84765625
    assert float(properties["norm_only_folded_bf16"]) == .84765625
    assert float(properties["expanded_bf16"]) == .84375
assert sum(t.get("name", "").startswith("test_local_vjp_preserves_epsilon_for_parallel_cotangents")
           for t in hc) == 9
assert any(t.get("name") == "test_hc_launches_distinct_injection_paths" for t in hc)
for case in parity:
    properties = {p.get("name"): p.get("value") for p in case.findall("properties/property")}
    for name in ("residual_next", "normalized", "dR", "dw"):
        assert properties[name + "_byte_mismatches"] == "0", (case.attrib, name)
    if "-True-" in case.get("name", ""):
        for name in ("du", "dalpha"):
            assert properties[name + "_byte_mismatches"] == "0", (case.attrib, name)

PY

python "$gate/qw4-12-target-trace.py" "$out" 2>&1 | tee "$out/trace.log"

python -m benchmarks.operators.norm.benchmark_qwen4_hc_combine_norm --device cuda \
  > "$out/benchmark.json"

cat > "$out/manual-review.md" <<'REVIEW'
# QW4-12 target qualification signoff

Status: automated tests, trace capture and benchmark complete. Manual review pending.

Use provider-trace.json, trace-summary.json and lowering/<variant>/<hash>/ together.
The TTGIR SSA hints describe a common IR form. Inspect the archived lowering when
the compiler uses a different representation. Opcode spelling is not an acceptance criterion.

- [ ] Follow the residual FMA operands to one BF16 round-to-nearest-even result
  in update and injected-norm variants. Match the BF16 store and, in fused, the
  FP32 widen that feeds the square and RMS reduction. For unfused confirm the
  norm loads the BF16 result of the preceding standalone update.
- [ ] Confirm the norm-only specialization reads the input BF16 residual
  directly. It has no residual update or residual output store.
- [ ] Compare fused and norm-only reduction layouts and the H-axis add tree
  for each weight dtype. Check lane/wave/warp mapping and any shared-memory
  stage. Confirm the FP32 folded affine and final BF16 store.
- [ ] Check dispatch timeline and ordered fold. On H100, match the native
  row-fold launches within the joint backward to the recorded extension and
  verify its build provenance. On gfx950, inspect ordered device adds under
  dU/dW fold ranges and the non-associative dW witness.
- [ ] Review raw unprofiled benchmark samples and allocator peaks. The
  backward measurement covers the shared joint VJP. Record any native drift
  separately from the exact local contract.

Reviewer, device, candidate hash, variant hashes and notes:
REVIEW
printf '%s\n' 'Automated gate complete. Target signoff requires manual-review.md.'
