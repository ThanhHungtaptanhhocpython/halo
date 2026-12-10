"""Build the offline-GRPO dataset for CC-OPD: constraint prompts, group completions, counterfactual rewards.

The frozen base model is both the run-start policy (it rolls each group's completions) and the
Self-CC-OPD teacher: every completion is forced-scored under the full constraint set and under each
leave-one-out prompt, and the clipped counterfactual shifts (scoring.py, Eq. 2-7) are aggregated
into one scalar reward per completion together with the programmatic constraint verifiers.

Training then runs on Halo's unmodified OfflineGRPOTrainer (scripts/training/grpo/offline.py):
with ``use_peft`` the trainer's KL reference is the base model with adapters disabled — the same
frozen base — so ``kl_beta`` carries CC-OPD's distillation term toward the teacher.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (  # noqa: E402
    MultiConstraintExample,
    example_loo_prompts,
    generate_multi_constraint_dataset,
    verify_all_constraints,
)
from if_data import (  # noqa: E402
    export_ifeval_json,
    ifeval_filter_set,
    load_ifeval_items,
    load_raw_if_multi_rows,
    select_if_examples,
)
from scoring import clip_counterfactual_shift, compute_counterfactual_shifts  # noqa: E402


def completion_reward(
    teacher_full_logps: list[float],
    teacher_loo_logps_list: list[list[float]],
    *,
    frac_satisfied: float,
    lam: float,
    clip_c: float,
    constraint_weight: float,
) -> float:
    """Scalar CC-OPD reward for one completion: clipped counterfactual shift mean + programmatic verifier bonus.

    The token-level reward of the paper (``r_t = -kl_hat_t + lam * clip(delta_t)``) is aggregated
    over the completion's tokens: the distillation term lives in the trainer as the run-start KL
    (``kl_beta`` toward the frozen base), so only the counterfactual and verifier parts are stored
    here. Tokens a constraint makes more likely under the full set than without it score positive.
    """
    deltas = compute_counterfactual_shifts(teacher_full_logps, teacher_loo_logps_list)
    clipped = clip_counterfactual_shift(deltas, clip_c=clip_c)
    counterfactual_score = lam * (sum(clipped) / len(clipped)) if clipped else 0.0
    return counterfactual_score + constraint_weight * frac_satisfied


def _response_token_logps(model, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> list[float]:
    """Forced-score ``response_ids`` after ``prompt_ids``; returns one log-prob per response token."""
    full_ids = torch.cat([prompt_ids, response_ids], dim=1)
    prompt_len = prompt_ids.shape[1]
    resp_len = response_ids.shape[1]
    logits = model(input_ids=full_ids).logits
    resp_logits = logits[:, prompt_len - 1 : prompt_len + resp_len - 1, :]
    log_probs = F.log_softmax(resp_logits.float(), dim=-1)
    token_logps = log_probs.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
    return token_logps.squeeze(0).tolist()


def _render_prompt(tokenizer, instruction: str) -> str:
    messages = [{"role": "user", "content": instruction}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _roll_completions(
    model,
    tokenizer,
    prompt_text: str,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> list[str]:
    """Sample ``group_size`` completions from the frozen base model for one rendered prompt."""
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    outs = model.generate(
        **inputs,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip()
        for out in outs
    ]


def build_group_row(
    model,
    tokenizer,
    example: MultiConstraintExample,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    lam: float,
    clip_c: float,
    constraint_weight: float,
    device: torch.device,
) -> dict | None:
    """Roll and score one constraint prompt into a Halo offline-GRPO row, or ``None`` if nothing rolled.

    The stored row follows Halo's schema (agent-docs/data/dataset-formats.md): ``prompt`` is a
    message list, each completion a one-turn assistant message list, ``rewards`` a parallel float
    list. The rendered chat text is only used in memory, for rolling and forced teacher scoring.
    """
    full_inst, loo_insts = example_loo_prompts(example)
    full_prompt_text = _render_prompt(tokenizer, full_inst)
    loo_prompt_ids = [
        tokenizer(_render_prompt(tokenizer, lp), return_tensors="pt")["input_ids"].to(device)
        for lp in loo_insts
    ]
    full_prompt_ids = tokenizer(full_prompt_text, return_tensors="pt")["input_ids"].to(device)

    completions = _roll_completions(
        model,
        tokenizer,
        full_prompt_text,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
    )

    scored: list[tuple[str, float]] = []
    for completion in completions:
        if not completion:
            continue
        response_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        if response_ids.shape[1] == 0:
            continue
        with torch.no_grad():
            full_logps = _response_token_logps(model, full_prompt_ids, response_ids)
            loo_logps = [_response_token_logps(model, ids, response_ids) for ids in loo_prompt_ids]
        _, frac = verify_all_constraints(completion, example.constraints)
        reward = completion_reward(
            full_logps,
            loo_logps,
            frac_satisfied=frac,
            lam=lam,
            clip_c=clip_c,
            constraint_weight=constraint_weight,
        )
        scored.append((completion, reward))
    if not scored:
        return None
    return {
        "prompt": [{"role": "user", "content": full_inst}],
        "completions": [[{"role": "assistant", "content": text}] for text, _ in scored],
        "rewards": [reward for _, reward in scored],
    }


def write_jsonl(rows: list[dict], path: Path) -> None:
    """Write offline-GRPO rows, refusing anything off Halo's schema before it reaches the trainer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            prompt = row["prompt"]
            if not (
                isinstance(prompt, list)
                and prompt
                and all(isinstance(m, dict) and m.get("role") and m.get("content") for m in prompt)
            ):
                raise ValueError("offline GRPO 'prompt' must be a non-empty message list, got a plain string")
            completions = row["completions"]
            if not (
                isinstance(completions, list)
                and completions
                and all(isinstance(c, list) and c and isinstance(c[0], dict) for c in completions)
            ):
                raise ValueError("offline GRPO 'completions' must be a non-empty list of message lists")
            rewards = row["rewards"]
            if len(completions) != len(rewards):
                raise ValueError(f"row has {len(completions)} completions but {len(rewards)} rewards")
            if not all(isinstance(r, (int, float)) for r in rewards):
                raise ValueError("offline GRPO 'rewards' must be a list of numbers")
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the CC-OPD offline-GRPO dataset.")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/cc_opd_data"))
    parser.add_argument("--num_synthetic_prompts", type=int, default=400,
                        help="prompts from constraints.py's generator")
    parser.add_argument("--num_if_prompts", type=int, default=1200,
                        help="prompts sampled from --if_source (2-5 constraints, IFEval-overlap filtered)")
    parser.add_argument("--if_source", type=str, default="allenai/IF_multi_constraints_upto5",
                        help="HF dataset id or local .jsonl of raw IF_multi_constraints rows")
    parser.add_argument("--ifeval_source", type=str, default="google/IFEval",
                        help="HF dataset id or local .jsonl used for the overlap filter and the eval export")
    parser.add_argument("--if_min_constraints", type=int, default=2)
    parser.add_argument("--if_max_constraints", type=int, default=5)
    parser.add_argument("--num_fresh_eval", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--clip_c", type=float, default=5.0)
    parser.add_argument("--constraint_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype).to(device)
    model.eval()

    # Real multi-constraint prompts from allenai/IF_multi_constraints_upto5, with a hard
    # filter removing 100% of prompts that overlap google/IFEval (full instruction or base
    # prompt, normalized), plus the synthetic generator from constraints.py.
    ifeval_items = load_ifeval_items(args.ifeval_source)
    ifeval_norm = ifeval_filter_set(ifeval_items)
    raw_if_rows = load_raw_if_multi_rows(args.if_source)
    if_examples, if_stats = select_if_examples(
        raw_if_rows,
        args.num_if_prompts,
        seed=args.seed,
        min_constraints=args.if_min_constraints,
        max_constraints=args.if_max_constraints,
        ifeval_norm=ifeval_norm,
    )
    synthetic_examples = generate_multi_constraint_dataset(args.num_synthetic_prompts, seed=args.seed)
    train_examples = synthetic_examples + if_examples
    fresh_examples = generate_multi_constraint_dataset(args.num_fresh_eval, seed=args.seed + 9999)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_ifeval_json(ifeval_items, args.output_dir / "ifeval_eval.json", model=args.model_name_or_path)
    print(
        json.dumps(
            {
                "ifeval_items": len(ifeval_items),
                "train_synthetic": len(synthetic_examples),
                "train_if": len(if_examples),
                "if_filter_stats": if_stats,
                "fresh_eval": len(fresh_examples),
            },
            indent=2,
        ),
        flush=True,
    )

    train_rows = []
    for i, ex in enumerate(train_examples):
        row = build_group_row(
            model, tokenizer, ex,
            group_size=args.group_size, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            lam=args.lam, clip_c=args.clip_c, constraint_weight=args.constraint_weight, device=device,
        )
        if row is not None:
            train_rows.append(row)
        print(f"train prompt {i + 1}/{len(train_examples)}", flush=True)

    write_jsonl(train_rows, args.output_dir / "train.jsonl")
    fresh = {
        "model": args.model_name_or_path,
        "seed": args.seed + 9999,
        "examples": [ex.to_dict() for ex in fresh_examples],
    }
    (args.output_dir / "fresh_eval.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "train_groups": len(train_rows),
                "train_examples": len(train_examples),
                "fresh_eval": len(fresh_examples),
                "ifeval_eval_exported": len(ifeval_items),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
