from __future__ import annotations

from cc_opd.loo_math import clip, compute_loo_reward, mock_logprobs_for_text
from cc_opd.loo_score import score_completion_mock
from cc_opd.constraints import make_constraint


def test_clip():
    assert clip(10, -5, 5) == 5
    assert clip(-10, -5, 5) == -5
    assert clip(1, -5, 5) == 1


def test_loo_reward_identity():
    full = [-1.0, -2.0, -1.5]
    # If LOO equals full, deltas are 0 → reward equals r_opd + verifier
    loo = {"c0": list(full), "c1": list(full)}
    r = compute_loo_reward(full, loo, lambda_=2.0, clip_c=5.0, pass_rate=1.0, verifier_weight=0.25)
    assert r.delta_agg == 0.0
    assert r.r_loo == 0.0
    assert abs(r.reward - (r.r_opd + 0.25)) < 1e-9


def test_loo_positive_when_full_preferred():
    full = [-1.0, -1.0, -1.0]
    loo = {"c0": [-3.0, -3.0, -3.0]}  # removing c0 hurts → positive delta
    r = compute_loo_reward(full, loo, lambda_=2.0, clip_c=5.0, pass_rate=0.0, verifier_weight=0.0)
    assert r.delta_agg > 0
    assert r.r_loo > 0
    assert r.reward > r.r_opd


def test_mock_logprobs_deterministic():
    a = mock_logprobs_for_text("hello world", context_key="full")
    b = mock_logprobs_for_text("hello world", context_key="full")
    c = mock_logprobs_for_text("hello world", context_key="loo:c0")
    assert a == b
    assert a != c


def test_score_completion_mock_runs():
    cons = [
        make_constraint("include_keyword", "c0", keyword="barriers"),
        make_constraint("postscript", "c1"),
    ]
    y = "There are barriers.\nP.S. ok"
    out = score_completion_mock("Explain X.", cons, y)
    assert "reward" in out
    assert out["pass_rate"] == 1.0
    assert out["length"] > 0
