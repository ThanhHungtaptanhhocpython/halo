"""Pure-Python CC-OPD counterfactual reward math (Eq. 2-7 of EMNLP 2026 Outstanding Paper 2026.emnlp-main.1037)."""

from __future__ import annotations

from collections.abc import Sequence


def compute_counterfactual_shifts(
    teacher_full_logps: Sequence[float],
    teacher_loo_logps_list: Sequence[Sequence[float]],
) -> list[float]:
    """Compute aggregate leave-one-out log-likelihood shift ``delta(t) = sum_i (l(C; t) - l(C \\ {c_i}; t))``."""
    num_tokens = len(teacher_full_logps)
    for loo_logps in teacher_loo_logps_list:
        if len(loo_logps) != num_tokens:
            raise ValueError(f"Token length mismatch: expected {num_tokens}, got {len(loo_logps)}")

    deltas = [0.0] * num_tokens
    for t in range(num_tokens):
        full_val = teacher_full_logps[t]
        deltas[t] = sum(full_val - loo_logps[t] for loo_logps in teacher_loo_logps_list)
    return deltas


def clip_counterfactual_shift(deltas: Sequence[float], clip_c: float = 5.0) -> list[float]:
    """Apply symmetric hard clipping ``delta_hat(t) = clip(delta(t), -c, +c)`` (Eq. 6)."""
    if clip_c < 0:
        raise ValueError(f"clip_c must be non-negative, got {clip_c}")
    return [max(-clip_c, min(clip_c, d)) for d in deltas]


def compute_cc_opd_rewards_list(
    student_logps: Sequence[float],
    teacher_full_logps: Sequence[float],
    teacher_loo_logps_list: Sequence[Sequence[float]],
    lam: float = 2.0,
    clip_c: float = 5.0,
) -> tuple[list[float], list[float], list[float]]:
    """Return ``(rewards, kl_hats, clipped_deltas)`` for sampled-token CC-OPD (Eq. 2, 4-7)."""
    num_tokens = len(student_logps)
    if len(teacher_full_logps) != num_tokens:
        raise ValueError(f"Length mismatch: student={num_tokens}, teacher_full={len(teacher_full_logps)}")

    raw_deltas = compute_counterfactual_shifts(teacher_full_logps, teacher_loo_logps_list)
    clipped_deltas = clip_counterfactual_shift(raw_deltas, clip_c=clip_c)

    kl_hats = [student_logps[t] - teacher_full_logps[t] for t in range(num_tokens)]
    rewards = [-kl_hats[t] + lam * clipped_deltas[t] for t in range(num_tokens)]
    return rewards, kl_hats, clipped_deltas
