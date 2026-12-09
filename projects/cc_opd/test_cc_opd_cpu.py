"""CPU unit tests for CC-OPD prompt ablation, counterfactual reward math, and constraint verifiers."""

from __future__ import annotations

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


def main() -> None:
    test_build_loo_prompts()
    test_cc_opd_reward_math()
    test_verifiers_and_dataset()
    print("ALL_CC_OPD_CPU_TESTS_PASSED")


if __name__ == "__main__":
    main()
