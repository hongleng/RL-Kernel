# GDN sigmoid gated RMSNorm

Qwen4-35B-A3B applies this operator to the GDN core output before its output
projection. Each token and value head is normalized independently.

## Entry point

```python
from rl_engine.ops.linear_attn import gdn_gated_rmsnorm

y = gdn_gated_rmsnorm(x, z, weight, eps=1e-6)
```

| Tensor | Shape | Dtype |
| --- | --- | --- |
| Core output `x` | `[T, HV, 128]` | BF16 or FP32 |
| Gate logits `z` | Same as `x` | Same as `x` |
| Shared plain `weight` | `[128]` | BF16 or FP32, independent of `x` |
| Output `y` | Same as `x` | Same as `x` |

Inputs share a device. `HV` is the positive local value-head count, with
`HV=32` in the unsharded Qwen4 geometry. Strided projection slices are accepted
and materialized as needed. At `T=0`, forward and backward skip the row
kernels. The output and activation gradients are empty. Backward materializes
the zero weight gradient with `zeros_like(weight)`, which may enqueue device
work on CUDA or HIP.

## Dispatch

| Device | Implementation | Validation status |
| --- | --- | --- |
| CPU | PyTorch provider | Local forward and first-order backward checks |
| NVIDIA CUDA | `_C.rmsnorm_gated_forward` and `_C.rmsnorm_gated_backward_dx` | H100 qualification pending |
| AMD ROCm | ROCm Triton gated kernels with shared RMSNorm row statistics | gfx950 qualification pending |

PyTorch HIP tensors use the CUDA device type, so the entry point checks for HIP
before selecting native CUDA. The requested provider must be available.
Native CUDA requires gated ABI 3 and accepts up to `2**31 - 1` elements in
`x` for 32-bit row offsets. Device row kernels run on the current stream.

## Numerics

The forward evaluates `rstd = rsqrt(mean(x²) + eps)` per row and computes
`((x * rstd) * weight) * sigmoid(z)` in FP32. The plain weight is used
directly. Only the result is cast to the activation dtype. The activation
gradient uses the saved FP32 `rstd`, two fixed row-local dot reductions, and an
explicit epsilon term. CUDA and Triton use explicit FP32 FMA for the projection
updates. CPU compensates the product rounding in the first residual. When
intermediate products approach FP32 range limits, the VJP carries a common
binary exponent outside the row computation. The gate derivative uses a stable
sigmoid slope for saturated logits. The FP32 weight contributions are folded
in the call's token-major then head-major order before casting to the weight
dtype. Aggregating the same weight across packed calls in canonical logical
order requires the caller to preserve FP32 row contributions until aggregation.
The public call returns the local gradient. Its tests verify contribution
order, padding exclusion, and final cast with a local canonical session.

Accuracy against the independent, same-source FP32 oracle uses the
[WS1 reduction thresholds](../contracts/ws1-numerical-precision-standard.md).
The Qwen4 tests also check the final BF16 store and compare gradients against
the mathematical FP64 oracle rounded to the relevant input dtype.

## Tests

```bash
python -m pytest tests/models/qwen4/test_gdn_gated_norm.py \
  tests/ops/linear_attn/test_gdn_gated_rmsnorm.py \
  tests/backends/cuda/test_gated_rmsnorm_binding.py
```

The operator gtest compares forward and all three gradients against an
independent PyTorch FP32 reference. The reference backward uses FP32 inputs
widened from the candidate's input values.

```bash
python tools/validation/operators/check_operator.py --op gdn_gated_rmsnorm \
  --candidate pytorch --device cpu --dtype bf16 --batch 1 --seq 2 --check-grad
```

For NVIDIA use `--candidate cuda --device cuda`. For ROCm use
`--candidate triton --device cuda`. To verify empty-input execution, trace
`test_empty_output_and_gradients[cuda]` or `[hip]` in the Qwen4 test file
and `test_empty_forward_and_backward` in the CUDA binding test file.
Verify that the gated forward and activation-gradient row kernels are absent
and identify any device work from zeroing the weight gradient separately.

To capture an execution trace and a sidecar tied to the checker JSON, run
`python -m tools.validation.operators.check_qw4_15 --backend cuda --out artifacts/gated-check`.
Use `--backend triton` on ROCm. Pass `--fixture` with the same saved CPU
`fixture.pt` on both devices for a cross-platform comparison.

## Performance notes

Run on either NVIDIA CUDA or ROCm to time forward plus the local VJP.

```bash
python -m benchmarks.operators.linear_attn.benchmark_gdn_gated_rmsnorm \
  --device cuda --dtype bf16 --tokens 257 --heads 32
```

Qualification uses 128 channels, 32 value heads and token counts 0, 1, 63,
64, 65 and 257. ROCm folds dW in one Triton launch, with columns in parallel
and FP32 additions in ascending token/head order. Verify launch count and
latency on MI350X or MI355X. Device performance measurements and FLA/vLLM
comparisons are pending.
