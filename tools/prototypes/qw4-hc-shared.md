# Shared Qwen4 HC arithmetic PoC

This experiment tests whether QW4-12 combine+norm and QW4-13 standalone write-back followed by norm-only can share residual arithmetic and a local backward pass. It pins [#1039 at `db91d6d8`](https://github.com/hongleng/RL-Kernel/commit/db91d6d894eb255a61923ea1daff247908f9545a) and [#946 at `115579ef`](https://github.com/dandan20031031/RL-Kernel/commit/115579ef0d24dd2407c36a0060da19d46b2e1f76). The [merge](https://github.com/hongleng/RL-Kernel/commit/ee92857ee5530a3f3acc6f4c74b39a667ff5d094) records both candidates as parents. The [tested code](https://github.com/hongleng/RL-Kernel/commit/6a25068fe665a1a51866372b385d986274a791a0) contains the arithmetic and replay scripts.

## Results

With identical FP32 gain bytes, explicit FP32 FMA followed by one BF16 round-to-nearest-even cast, and the two cotangents joined in FP32 before the local update VJP, the two paths matched bitwise on CPU and SM86 for all seven applicable tensors. These were the updated residual, normalized output, dResidual, dBlock, dGain, dLogits, and norm-weight gradient. The CPU run uses the public CPU combine+norm path. The SM86 run executes the fused Triton kernel and the standalone Triton write-back tile plus norm-only. Fixtures cover cancellation, BF16 midpoints, random input, packed and split tokens, strided inputs, empty input, unit gain, and no pending update. Packed/split norm-weight gradients use the original logical token order for the FP32 fold.

| Witness | Measured result |
| --- | --- |
| CPU FMA rounding | At `[0,0,0]`, BF16 residual `-2.328125`, block `1.9609375`, logit `1.515625`, and FP32 gain bits `0x3f97f6c7` give `0xb885` with FMA and `0xb886` with the current standalone CPU reference. |
| SM86 H2048 reduction | Place `[1e8, 1, -1e8, 1]` at hidden columns `[0, 1, 1024, 1025]`, with unit block. The #1039 Triton reducer gives dGain `1` and the #946 Torch sum gives `2`. The FP64 sum is `2`. |
| BF16 split gradient loss | The minimal joint fixture yields dBlock `0.0030059814453125` (`0x3b45`). Ordinary split autograd yields `0`. |
| Left fold and fixed adjacent-pair tree | For `[1e8, 1, -1e8, 1]`, the fold gives `1` and the tree `0`. For `[1, 1, 1e8, -1e8]`, the fold gives `0` and the tree `2`. The FP64 sum is `2` in both cases. The current CPU and SM86 stream sums agreed on the tested fixtures. |
| FP32 gain | SM86 Torch and Triton differed at 143 of 512 sweep inputs. Materializing the #946 Triton expression reproduced its inline write-back bits on the sweep and the random fixture. |
| Existing CPU regression tests | 16 passed, 84 deselected with the command below. |

The left fold and H2048 reducer are a compatibility choice for a shared follow-up. The accuracy benefit of a reduction order depends on the input. Target-card latency, gfx950 joint parity, and the SM90 PDL chain are open. The existing forward kernels remain separate in the proposal, and QW4-44 owns the CUDA ablation.

## Replay

From a clean RL-Kernel checkout, fetch the experiment from the fork and run from the repository root. The recorded environment used Python 3.12.12, Torch 2.12.1+cu126, Triton 3.7.1, and pytest 9.1.1. Use an activated environment with those versions for comparison with the recorded outputs. The CUDA command requires an NVIDIA GPU, and the recorded parity run used SM86.

```bash
git fetch https://github.com/hongleng/RL-Kernel.git refs/heads/prototype/qw4-hc-shared
git switch --detach FETCH_HEAD
git rev-parse HEAD
sha256sum -c tools/prototypes/qw4-hc-sources.sha256

python -m tools.prototypes.qw4_hc_shared
python -m tools.prototypes.qw4_hc_shared --device cuda
python -m pytest -q tests/models/qwen4/test_hc_combine_norm.py \
  tests/ops/mhc/test_qwen4_hc_lowrank_mix.py -k cpu
```

[Replay source and assertions](qw4_hc_shared.py) · [Triton gain probe](qw4_hc_gain_cuda.py) · [CPU results](qw4-hc-cpu.log) · [SM86 results](qw4-hc-sm86.log) · [Source and evidence checksums](qw4-hc-sources.sha256) · [QW4-12 tests](../../tests/models/qwen4/test_hc_combine_norm.py) · [QW4-13 tests](../../tests/ops/mhc/test_qwen4_hc_lowrank_mix.py)
