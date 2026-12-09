"""CPU unit tests for CC-OPD prompt ablation, counterfactual reward math, and constraint verifiers."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (
    ConstraintSpec,
    build_loo_prompts,
    generate_multi_constraint_dataset,
    verify_all_constraints,
    verify_constraint,
)
from scoring import clip_counterfactual_shift, compute_cc_opd_rewards_list, compute_counterfactual_shifts


def test_build_loo_prompts() -> None:
    c1 = ConstraintSpec("max_words", 50, "Use at most 50 words.")
    c2 = ConstraintSpec("include_keyword", "energy", "Include the word 'energy' at least once.")
    c3 = ConstraintSpec("forbid_word", "simply", "Do not use the word 'simply'.")

    full_prompt, loos = build_loo_prompts("Explain tides.", [c1, c2, c3])
    assert len(loos) == 3
    for c in (c1, c2, c3):
        assert c.clause in full_prompt

    assert c1.clause not in loos[0] and c2.clause in loos[0] and c3.clause in loos[0]
    assert c2.clause not in loos[1] and c1.clause in loos[1] and c3.clause in loos[1]
    assert c3.clause not in loos[2] and c1.clause in loos[2] and c2.clause in loos[2]


def test_cc_opd_reward_math() -> None:
    # 1. Zero aggregate shift must reduce identically to vanilla sampled-token OPD: -(student - teacher_full).
    student = [-1.2, -0.5, -2.0]
    teacher_full = [-1.0, -0.8, -1.5]
    teacher_loo = [
        [-1.0, -0.8, -1.5],
        [-1.0, -0.8, -1.5],
    ]
    rewards, kl_hats, clipped_deltas = compute_cc_opd_rewards_list(student, teacher_full, teacher_loo)
    for t in range(3):
        assert math.isclose(clipped_deltas[t], 0.0, abs_tol=1e-9)
        assert math.isclose(rewards[t], -(student[t] - teacher_full[t]), abs_tol=1e-9)
        assert math.isclose(kl_hats[t], student[t] - teacher_full[t], abs_tol=1e-9)

    # 2. Positive & negative attribution + symmetric hard clipping (Eq. 4-7).
    deltas = compute_counterfactual_shifts(
        [-0.5, -2.0],
        [[-4.5, -0.5], [-4.5, -0.5]],  # delta = [+8.0, -3.0]
    )
    assert math.isclose(deltas[0], 8.0, abs_tol=1e-9)
    assert math.isclose(deltas[1], -3.0, abs_tol=1e-9)
    clipped = clip_counterfactual_shift(deltas, clip_c=5.0)
    assert math.isclose(clipped[0], 5.0, abs_tol=1e-9)
    assert math.isclose(clipped[1], -3.0, abs_tol=1e-9)

    rewards2, _, _ = compute_cc_opd_rewards_list(
        [-1.0, -1.0],
        [-0.5, -2.0],
        [[-4.5, -0.5], [-4.5, -0.5]],
        lam=2.0,
        clip_c=5.0,
    )
    # t=0: -( -1.0 - (-0.5) ) + 2.0 * 5.0 = 0.5 + 10.0 = 10.5
    # t=1: -( -1.0 - (-2.0) ) + 2.0 * (-3.0) = -1.0 - 6.0 = -7.0
    assert math.isclose(rewards2[0], 10.5, abs_tol=1e-9)
    assert math.isclose(rewards2[1], -7.0, abs_tol=1e-9)


def test_verifiers_and_dataset() -> None:
    assert verify_constraint("one two three", ConstraintSpec("max_words", 3, ""))
    assert not verify_constraint("one two three four", ConstraintSpec("max_words", 3, ""))
    assert verify_constraint("one two three", ConstraintSpec("min_words", 3, ""))
    assert verify_constraint("Solar Energy helps.", ConstraintSpec("include_keyword", "energy", ""))
    assert verify_constraint("Clean power helps.", ConstraintSpec("forbid_word", "simply", ""))
    assert not verify_constraint("It simply works.", ConstraintSpec("forbid_word", "simply", ""))
    assert verify_constraint("- one\n- two", ConstraintSpec("bullet_count", 2, ""))
    assert verify_constraint('```json\n{"a": 1}\n```', ConstraintSpec("json_format", "dict", ""))
    assert not verify_constraint("[1, 2]", ConstraintSpec("json_format", "dict", ""))

    ds = generate_multi_constraint_dataset(20, seed=42)
    assert len(ds) == 20
    all_ok, frac = verify_all_constraints("unrelated", ds[0].constraints)
    assert isinstance(all_ok, bool) and 0.0 <= frac <= 1.0


def test_completion_reward_aggregation() -> None:
    from prepare_offline_grpo_data import completion_reward, write_jsonl

    # Teacher log-probs identical under full and LOO prompts: only the verifier bonus survives.
    flat = [-1.0, -2.0, -1.5]
    r = completion_reward(flat, [list(flat), list(flat)], frac_satisfied=0.5, lam=2.0, clip_c=5.0, constraint_weight=1.0)
    assert math.isclose(r, 0.5, abs_tol=1e-9)

    # Positive counterfactual shift (full set likes the token more than the LOO sets) raises the reward,
    # the symmetric clip caps it, and the verifier fraction adds on top.
    r2 = completion_reward(
        [-1.0], [[-4.0], [-4.0]], frac_satisfied=0.25, lam=2.0, clip_c=5.0, constraint_weight=1.0
    )
    # delta = (-1.0 - -4.0) + (-1.0 - -4.0) = 6.0 -> clipped to 5.0 -> 2.0*5.0 + 1.0*0.25
    assert math.isclose(r2, 10.25, abs_tol=1e-9)

    # write_jsonl enforces Halo's offline-GRPO schema: prompt as a message list, completions as
    # message lists, rewards as a parallel number list.
    import tempfile

    good = {
        "prompt": [{"role": "user", "content": "p"}],
        "completions": [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]],
        "rewards": [1.0, 2.0],
    }
    with tempfile.TemporaryDirectory() as tmp:
        ok = Path(tmp) / "ok.jsonl"
        write_jsonl([good], ok)
        lines = ok.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0]) == good
        bad_rows = [
            {"prompt": "p", "completions": good["completions"], "rewards": good["rewards"]},  # string prompt
            {"prompt": [], "completions": good["completions"], "rewards": good["rewards"]},  # empty prompt
            {"prompt": good["prompt"], "completions": ["a"], "rewards": [1.0]},  # completions not message lists
            {"prompt": good["prompt"], "completions": good["completions"], "rewards": [1.0]},  # length mismatch
            {"prompt": good["prompt"], "completions": good["completions"], "rewards": ["x", "y"]},  # non-numeric rewards
        ]
        for bad in bad_rows:
            try:
                write_jsonl([bad], ok)
                raise AssertionError(f"write_jsonl accepted a bad row: {bad}")
            except ValueError:
                pass


def test_fresh_eval_roundtrip() -> None:
    import tempfile

    from eval_cc_opd import _load_examples

    ds = generate_multi_constraint_dataset(5, seed=7)
    payload = {"model": "m", "seed": 7, "examples": [ex.to_dict() for ex in ds]}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fresh_eval.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded = _load_examples(path)
    assert len(loaded) == 5
    assert all(loaded[i][0] == ds[i].query for i in range(5))
    assert all(tuple(specs) == ds[i].constraints for (q, specs), i in zip(loaded, range(5)))


def main() -> None:
    test_build_loo_prompts()
    test_cc_opd_reward_math()
    test_verifiers_and_dataset()
    test_completion_reward_aggregation()
    test_fresh_eval_roundtrip()
    print("ALL_CC_OPD_CPU_TESTS_PASSED")


if __name__ == "__main__":
    main()
