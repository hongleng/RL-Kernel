#!/usr/bin/env bash
set -euo pipefail

cd /opt/pr707-source
base=e9d52e95226b62d826f0a224bafad2cab3ed7538
out=${1:-/workspace/pr707-maintainer-h100}
mkdir "$out"
export CUDA_VISIBLE_DEVICES=0
unset RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP
sha256sum -c /opt/pr707-validation/extension.sha256
nvidia-smi > "$out/nvidia-smi.txt"
cp /opt/pr707-validation/{candidate.patch,extension.sha256} "$out/"
cp /opt/task19-image-build/build.json "$out/prebuilt-build.json"
python -m tools.validation.operators.compare_fused_logp_ownership \
    --baseline "$base" --output "$out/comparison.json" 2>&1 | tee "$out/comparison.log"
python -m pytest -q -rs -p no:cacheprovider --junitxml="$out/gpu.xml" \
    tests/ops/test_op_accuracy.py::test_fused_logp_indexed_out_only_updates_valid_rows \
    tests/ops/test_op_accuracy.py::test_fused_logp_indexed_fp32_output \
    tests/ops/test_op_accuracy.py::test_fused_logp_online_indexed_out_only_updates_valid_rows \
    tests/ops/test_op_accuracy.py::test_fused_logp_online_indexed_fp32_output \
    tests/backends/cuda/test_fused_logp_chunked_backward.py \
    tests/backends/cuda/test_fused_logp_backward_indexing.py \
    -k 'not long_sequence_backward_workspace and not guards_tensor_device' \
    2>&1 | tee "$out/gpu.log"
python - "$out/gpu.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = ET.parse(sys.argv[1]).findall(".//testcase")
assert cases and all(case.find("skipped") is None for case in cases), "GPU tests were skipped"
PY
(cd "$out" && sha256sum candidate.patch extension.sha256 prebuilt-build.json comparison.json \
    comparison.log gpu.xml gpu.log nvidia-smi.txt > SHA256SUMS)
