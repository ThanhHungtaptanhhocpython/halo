"""Pure CC-OPD leave-one-out reward math (no model I/O)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class LOOResult:
    token_logprobs_full: list[float]
    token_logprobs_loo: dict[str, list[float]]  # constraint_id -> per-token logprobs
    delta_per_constraint: dict[str, list[float]]
    delta_sum_per_token: list[float]
    clipped_per_token: list[float]
    delta_agg: float
    mean_logprob_full: float
    r_opd: float
    r_loo: float
    r_verifier: float
    reward: float
    length: int


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def compute_loo_reward(
    logprobs_full: list[float],
    logprobs_loo: dict[str, list[float]],
    *,
    lambda_: float = 2.0,
    clip_c: float = 5.0,
    pass_rate: float = 0.0,
    verifier_weight: float = 0.25,
    ref_logprobs: list[float] | None = None,
) -> LOOResult:
    """Aggregate token-level LOO shifts into a sequence reward.

    δ_i(t) = log P_T(y_t | C) - log P_T(y_t | C\\{c_i})
    Δ = sum_t clip(sum_i δ_i(t), -c, +c)
    r_OPD = mean(log P_T - log π_ref)  (or mean log P_T if ref missing)
    r = r_OPD + λ * Δ / L + w * pass_rate
    """
    L = len(logprobs_full)
    if L == 0:
        raise ValueError("empty completion logprobs")
    for cid, lp in logprobs_loo.items():
        if len(lp) != L:
            raise ValueError(f"length mismatch for {cid}: {len(lp)} vs {L}")

    delta_per: dict[str, list[float]] = {}
    for cid, lp in logprobs_loo.items():
        delta_per[cid] = [logprobs_full[t] - lp[t] for t in range(L)]

    delta_sum = [
        sum(delta_per[cid][t] for cid in delta_per) for t in range(L)
    ]
    clipped = [clip(x, -clip_c, clip_c) for x in delta_sum]
    delta_agg = float(sum(clipped))

    mean_full = float(sum(logprobs_full) / L)
    if ref_logprobs is None:
        r_opd = mean_full
    else:
        if len(ref_logprobs) != L:
            raise ValueError("ref_logprobs length mismatch")
        r_opd = float(sum(logprobs_full[t] - ref_logprobs[t] for t in range(L)) / L)

    r_loo = float(lambda_ * delta_agg / L)
    r_ver = float(verifier_weight * pass_rate)
    reward = r_opd + r_loo + r_ver

    return LOOResult(
        token_logprobs_full=list(logprobs_full),
        token_logprobs_loo={k: list(v) for k, v in logprobs_loo.items()},
        delta_per_constraint=delta_per,
        delta_sum_per_token=delta_sum,
        clipped_per_token=clipped,
        delta_agg=delta_agg,
        mean_logprob_full=mean_full,
        r_opd=r_opd,
        r_loo=r_loo,
        r_verifier=r_ver,
        reward=reward,
        length=L,
    )


def mock_logprobs_for_text(text: str, *, context_key: str, salt: float = 0.0) -> list[float]:
    """Deterministic pseudo log-probs for CI without a real teacher.

    Produces one score per whitespace-separated token (plus a trailing eos).
    """
    toks = text.split() or [""]
    out: list[float] = []
    for i, tok in enumerate(toks):
        h = sum(ord(ch) for ch in tok) + i * 17 + sum(ord(ch) for ch in context_key)
        # map to roughly [-4, -0.5]
        out.append(-0.5 - ((h % 350) / 100.0) + salt)
    out.append(-0.1 + (0.01 * (len(context_key) % 7)) + salt)  # eos-like
    # ensure finite
    return [x if math.isfinite(x) else -1.0 for x in out]
