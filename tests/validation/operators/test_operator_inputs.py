# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse

import pytest
import torch

from rl_engine.ops.linear_attn._gdn_gated_rmsnorm import PyTorchGatedRMSNorm
from rl_engine.validation.operators import operator_specs, run_operator_suite
from rl_engine.validation.operators.operator_inputs import make_operator_inputs, operator_shape_name
from rl_engine.validation.operators.operator_specs import (
    OP_SPECS,
    make_candidate,
    make_operator_case,
    operator_names,
)


def _args(**overrides):
    values = {
        "batch": 1,
        "seq": 2,
        "vocab": 17,
        "seed": 123,
        "input_mode": "constant",
        "constant_value": 0.5,
        "token_value": 3,
        "normalized_dim": 128,
        "n_heads": 32,
        "head_dim": 128,
        "k_dim": 16,
        "n_dim": 32,
        "theta": 1.0e6,
        "eps": 1.0e-6,
        "arch_key": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize(
    "op_name",
    [
        "rms_norm",
        "qk_norm",
        "pack",
        "matmul",
        "det_gemm",
        "attention",
        "logp",
        "linear_logp",
        "batch_invariant_logp",
        "rope",
        "silu",
        "swiglu",
        "embedding",
        "lm_head",
        "kv_cache_attention",
    ],
)
def test_operator_inputs_support_all_issue_108_ops(op_name):
    args = _args()
    inputs = make_operator_inputs(op_name, args, torch.float32, torch.device("cpu"))

    assert inputs
    assert operator_shape_name(op_name, args)


def test_constant_logp_inputs_are_deterministic():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["logits"], torch.full((1, 2, 17), 0.5))
    assert torch.equal(inputs["token_ids"], torch.full((1, 2), 3, dtype=torch.long))


def test_constant_batch_invariant_logp_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("batch_invariant_logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["logits"], torch.full((1, 2, 17), 0.5))
    assert torch.equal(inputs["target_ids"], torch.full((1, 2), 3, dtype=torch.long))


def test_random_logp_inputs_are_seeded():
    args = _args(input_mode="random", seed=7)
    first = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))
    second = make_operator_inputs("logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(first["logits"], second["logits"])
    assert torch.equal(first["token_ids"], second["token_ids"])


def test_cp_attention_operator_spec_registers_backward_grad_inputs():
    args = _args(op="cp_attention", input_mode="constant", batch=1, seq=2)

    assert "cp_attention" in operator_names()
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    candidate = make_candidate(argparse.Namespace(**{**vars(args), "candidate": "pytorch"}))

    assert case.op_class == "attention"
    assert case.grad_input_names == ("q", "k", "v")
    assert candidate.name == "pytorch-cp_attention"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_gated_rmsnorm_gtest_checks_all_local_gradients(dtype):
    args = _args(op="gdn_gated_rmsnorm", candidate="pytorch", input_mode="random")
    case = make_operator_case(args, dtype, torch.device("cpu"))
    assert case.inputs["x"].shape == case.inputs["z"].shape == (2, 32, 128)
    assert case.inputs["weight"].shape == (128,)

    report = run_operator_suite(
        args.op, candidates=[make_candidate(args)], cases=[case], check_grad=True
    )
    assert report.passed
    outputs = report.candidates[0].cases[0].outputs
    assert all(check.gold_dtype == "torch.float32" for check in outputs)
    assert tuple(check.message for check in outputs[1:]) == (
        "gradient:x",
        "gradient:z",
        "gradient:weight",
    )


def test_gated_rmsnorm_checker_rejects_provider_family_mismatch(monkeypatch):
    args = _args(op="gdn_gated_rmsnorm", candidate="cuda")
    providers = OP_SPECS[args.op].candidate_paths
    monkeypatch.setitem(providers, "cuda", providers["pytorch"])
    with pytest.raises(RuntimeError, match="requested 'cuda'.*provider reports 'pytorch'"):
        make_candidate(args)


def test_gated_rmsnorm_checker_rejects_missing_provider_family(monkeypatch):
    args = _args(op="gdn_gated_rmsnorm", candidate="cuda")
    cpu_provider = PyTorchGatedRMSNorm()
    monkeypatch.setattr(operator_specs, "_load_object", lambda _: lambda: cpu_provider.__call__)
    with pytest.raises(RuntimeError, match="requested 'cuda'.*provider reports None"):
        make_candidate(args)


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_gated_rmsnorm_checker_rejects_cpu_for_gpu_provider(backend):
    args = _args(op="gdn_gated_rmsnorm", candidate=backend)
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    with pytest.raises(RuntimeError, match=f"candidate {backend} requires"):
        run_operator_suite(args.op, candidates=[make_candidate(args)], cases=[case])


def test_gated_rmsnorm_registered_fp32_dx_keeps_epsilon_for_uniform_rows():
    args = _args(op="gdn_gated_rmsnorm", seq=1)
    case = make_operator_case(args, torch.float32, torch.device("cpu"))
    x = torch.full_like(case.inputs["x"], 0.0625).requires_grad_()
    z = torch.zeros_like(case.inputs["z"])
    weight = torch.ones_like(case.inputs["weight"])

    y = case.gold_fn(x, z, weight, eps=args.eps)
    (dx,) = torch.autograd.grad(y, x, torch.full_like(y, 1024.0))

    # Decimal oracle for 512 * eps / (0.0625**2 + eps)**1.5.
    expected = torch.full_like(x, 2.096346951253094)
    torch.testing.assert_close(dx, expected, atol=1e-6, rtol=0)


def test_constant_linear_logp_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("linear_logp", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["hidden"], torch.full((1, 2, 128), 0.5))
    assert torch.equal(inputs["lm_head_weight"], torch.full((17, 128), 0.51))
    assert torch.equal(inputs["target_ids"], torch.full((1, 2), 3, dtype=torch.long))
    assert inputs["bias"] is None


def test_constant_embedding_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5, token_value=3)
    inputs = make_operator_inputs("embedding", args, torch.float32, torch.device("cpu"))

    assert torch.equal(inputs["token_ids"], torch.full((1, 2), 3, dtype=torch.long))
    assert inputs["weight"].shape == (17, 128)
    assert inputs["weight"].dtype is torch.float32
    assert torch.equal(inputs["weight"], torch.full((17, 128), 0.5))
    assert operator_shape_name("embedding", args) == "1x2x17x128"


def test_constant_lm_head_inputs_match_operator_contract():
    args = _args(input_mode="constant", constant_value=0.5)
    inputs = make_operator_inputs("lm_head", args, torch.float32, torch.device("cpu"))

    assert inputs["hidden"].shape == (1, 2, 128)
    assert inputs["weight"].shape == (17, 128)
    assert inputs["hidden"].dtype is torch.float32
    assert inputs["weight"].dtype is torch.float32
    assert torch.equal(inputs["hidden"], torch.full((1, 2, 128), 0.5))
    assert torch.equal(inputs["weight"], torch.full((17, 128), 0.51))
    assert inputs["bias"] is None
    assert operator_shape_name("lm_head", args) == "1x2x128x17"
