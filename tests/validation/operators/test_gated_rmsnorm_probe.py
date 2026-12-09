# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest

from tools.validation.operators import probe_gdn_gated_rmsnorm_dx as probe


def test_probe_reports_pending_and_diagnostic_mismatches_without_failing(capsys):
    assert probe.main() == 0
    lines = capsys.readouterr().out.splitlines()
    radial = next(line for line in lines if line.startswith("case=extreme-radial "))
    assert "classification=diagnostic" in radial
    assert "gold_pass=False" in radial and "oracle_pass=True" in radial
    assert "formal_status=excluded" in radial and "formal_failure=False" in radial
    for case in ("negative-tail", "mixed-exponent"):
        line = next(line for line in lines if line.startswith(f"case={case} "))
        assert "classification=contract-undetermined" in line and "formal_failure=False" in line
    assert "qualification_failed_cases=0" in lines


def test_mixed_exponent_diagnostics_keep_both_oracles_distinct():
    cases = {case.name: case for case in probe._cases()}
    small = probe._oracle(cases["mixed-exponent"])
    projected = probe._oracle(cases["mixed-exponent-projection"])
    assert small[0, 0, 1].item() == pytest.approx(3.761581923e-37, rel=1e-8, abs=0)
    assert projected[0, 0, 2].item() == pytest.approx(0.5, rel=1e-12)
    assert cases["mixed-exponent-projection"].classification == "contract-undetermined"


def test_probe_reports_the_historical_negative_tail_cases(capsys):
    assert probe.main() == 0
    lines = capsys.readouterr().out.splitlines()
    for output, expected in (("forward", 0.12291), ("dx", 0.04089), ("dw", 0.04097)):
        line = next(line for line in lines if line.startswith(f"case=negative-tail-{output} "))
        fields = dict(field.split("=", 1) for field in line.split())
        assert fields["classification"] == "contract-undetermined"
        assert fields["formal_status"] == "excluded"
        assert fields["formal_failure"] == "False"
        assert float(fields["math_oracle"]) == pytest.approx(expected, rel=1e-3)


def test_probe_counts_required_regressions_in_exit_status(monkeypatch, capsys):
    real_op = probe.gdn_gated_rmsnorm

    def bad_candidate(*args, **kwargs):
        return 2 * real_op(*args, **kwargs)

    monkeypatch.setattr(probe, "gdn_gated_rmsnorm", bad_candidate)
    assert probe.main() == 1
    lines = capsys.readouterr().out.splitlines()
    for case in ("uniform-one", "uniform-one-hi", "cotangent-overflow", "positive-tail"):
        line = next(line for line in lines if line.startswith(f"case={case} "))
        assert "classification=qualification" in line and "formal_failure=True" in line
