"""Teacher leave-one-out force scoring + sequence rewards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constraints import Constraint, pass_rate
from .loo_math import compute_loo_reward, mock_logprobs_for_text
from .prompts import loo_contexts
from .rollouts import read_jsonl, write_rollouts


def score_completion_mock(
    query: str,
    constraints: list[Constraint],
    completion: str,
    *,
    lambda_: float = 2.0,
    clip_c: float = 5.0,
    verifier_weight: float = 0.25,
) -> dict[str, Any]:
    contexts = loo_contexts(query, constraints)
    # Encode context identity into salt so LOO differs from full
    full_lp = mock_logprobs_for_text(completion, context_key="full", salt=0.0)
    loo_lp: dict[str, list[float]] = {}
    for c in constraints:
        # Dropping a constraint changes the salt/key → different logprobs
        loo_lp[c.id] = mock_logprobs_for_text(
            completion, context_key=f"loo:{c.id}", salt=0.15 + 0.02 * len(c.id)
        )
    # Align lengths (mock uses same tokenization of completion)
    L = len(full_lp)
    loo_lp = {k: v[:L] + [v[-1]] * max(0, L - len(v)) if len(v) < L else v[:L] for k, v in loo_lp.items()}

    pr = pass_rate(completion, constraints)
    result = compute_loo_reward(
        full_lp,
        loo_lp,
        lambda_=lambda_,
        clip_c=clip_c,
        pass_rate=pr,
        verifier_weight=verifier_weight,
        ref_logprobs=None,
    )
    return {
        "reward": result.reward,
        "r_opd": result.r_opd,
        "r_loo": result.r_loo,
        "r_verifier": result.r_verifier,
        "delta_agg": result.delta_agg,
        "pass_rate": pr,
        "length": result.length,
        "backend": "mock",
    }


def _teacher_token_logprobs(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    completion: str,
    device: str,
) -> list[float]:
    import torch

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    comp_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits
    # logprob of each completion token given previous
    logprobs: list[float] = []
    prompt_len = prompt_ids.shape[1]
    for i in range(comp_ids.shape[1]):
        pos = prompt_len + i - 1
        if pos < 0:
            continue
        token_id = int(comp_ids[0, i].item())
        lp = torch.log_softmax(logits[0, pos], dim=-1)[token_id]
        logprobs.append(float(lp.item()))
    return logprobs


def score_completion_hf(
    query: str,
    constraints: list[Constraint],
    completion: str,
    *,
    model,
    tokenizer,
    device: str,
    lambda_: float = 2.0,
    clip_c: float = 5.0,
    verifier_weight: float = 0.25,
) -> dict[str, Any]:
    contexts = loo_contexts(query, constraints)
    full_lp = _teacher_token_logprobs(model, tokenizer, contexts["full"], completion, device)
    if not full_lp:
        return {
            "reward": 0.0,
            "r_opd": 0.0,
            "r_loo": 0.0,
            "r_verifier": verifier_weight * pass_rate(completion, constraints),
            "delta_agg": 0.0,
            "pass_rate": pass_rate(completion, constraints),
            "length": 0,
            "backend": "hf",
            "error": "empty_logprobs",
        }
    loo_lp: dict[str, list[float]] = {}
    L = len(full_lp)
    for c in constraints:
        lp = _teacher_token_logprobs(model, tokenizer, contexts[c.id], completion, device)
        if len(lp) < L:
            lp = lp + [lp[-1] if lp else -10.0] * (L - len(lp))
        loo_lp[c.id] = lp[:L]

    pr = pass_rate(completion, constraints)
    result = compute_loo_reward(
        full_lp,
        loo_lp,
        lambda_=lambda_,
        clip_c=clip_c,
        pass_rate=pr,
        verifier_weight=verifier_weight,
    )
    return {
        "reward": result.reward,
        "r_opd": result.r_opd,
        "r_loo": result.r_loo,
        "r_verifier": result.r_verifier,
        "delta_agg": result.delta_agg,
        "pass_rate": pr,
        "length": result.length,
        "backend": "hf",
    }


def score_rollouts_file(
    rollouts_path: Path,
    out_path: Path,
    *,
    backend: str = "mock",
    teacher: str = "Qwen/Qwen2.5-7B-Instruct",
    lambda_: float = 2.0,
    clip_c: float = 5.0,
    verifier_weight: float = 0.25,
    device: str | None = None,
) -> int:
    rows = read_jsonl(rollouts_path)
    model = tokenizer = None
    if backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(teacher, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(teacher, torch_dtype="auto", trust_remote_code=True)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

    scored: list[dict[str, Any]] = []
    for row in rows:
        cons = [Constraint(**c) for c in row["constraints"]]
        new_comps = []
        for comp in row["completions"]:
            text = comp["text"]
            if backend == "mock":
                scores = score_completion_mock(
                    row["query"],
                    cons,
                    text,
                    lambda_=lambda_,
                    clip_c=clip_c,
                    verifier_weight=verifier_weight,
                )
            else:
                assert model is not None and tokenizer is not None and device is not None
                scores = score_completion_hf(
                    row["query"],
                    cons,
                    text,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    lambda_=lambda_,
                    clip_c=clip_c,
                    verifier_weight=verifier_weight,
                )
            new_comps.append({**comp, **scores})
        scored.append({**row, "completions": new_comps})

    write_rollouts(out_path, scored)
    return len(scored)
