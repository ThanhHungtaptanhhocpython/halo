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
import os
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
    ifeval_near_dup_ngrams,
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


def _response_token_logps_batch(
    model,
    prompt_ids: torch.Tensor,
    responses: list[torch.Tensor],
    pad_id: int,
) -> list[list[float]]:
    """Forced-score a batch of completions after one prompt; one log-prob list per completion.

    Responses are right-padded to the longest; positions beyond each response's true length
    are sliced off, so padding never leaks into the returned log-probs.
    """
    max_len = max(r.shape[0] for r in responses)
    padded = torch.full((len(responses), max_len), pad_id, dtype=torch.long, device=prompt_ids.device)
    lengths = []
    for i, resp in enumerate(responses):
        padded[i, : resp.shape[0]] = resp
        lengths.append(resp.shape[0])
    full_ids = torch.cat([prompt_ids.expand(len(responses), -1), padded], dim=1)
    prompt_len = prompt_ids.shape[1]
    logits = model(input_ids=full_ids).logits
    resp_logits = logits[:, prompt_len - 1 : prompt_len - 1 + max_len, :]
    log_probs = F.log_softmax(resp_logits.float(), dim=-1)
    gathered = log_probs.gather(-1, padded.unsqueeze(-1)).squeeze(-1)  # [B, max_len]
    return [gathered[i, : lengths[i]].tolist() for i in range(len(responses))]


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
    """Sample ``group_size`` completions from the frozen base model for one rendered prompt.

    A completion that hits ``max_new_tokens`` before EOS comes back as ``""``: the trainer would close it
    with EOS and teach a mid-sentence stop, and its verifier score would judge a cut-off text.
    """
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    outs = model.generate(
        **inputs,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        num_return_sequences=group_size,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    eos_id = tokenizer.eos_token_id
    return [
        tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip() if (out[prompt_len:] == eos_id).any() else ""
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
        tokenizer(_render_prompt(tokenizer, lp), return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        for lp in loo_insts
    ]
    full_prompt_ids = tokenizer(full_prompt_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    completions = _roll_completions(
        model,
        tokenizer,
        full_prompt_text,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
    )

    responses: list[tuple[str, torch.Tensor]] = []
    for completion in completions:
        if not completion:
            continue
        response_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if response_ids.shape[1] == 0:
            continue
        responses.append((completion, response_ids.squeeze(0).to(device)))
    if len(responses) < 2:  # a group needs two completions to carry an advantage
        return None

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        # One batched forward per prompt (full + each LOO) over the whole group.
        full_logps_list = _response_token_logps_batch(model, full_prompt_ids, [r for _, r in responses], pad_id)
        loo_per_prompt = [
            _response_token_logps_batch(model, ids, [r for _, r in responses], pad_id) for ids in loo_prompt_ids
        ]
    # loo_per_prompt[j][i] = logps of completion i under LOO prompt j -> regroup per completion.
    loo_logps_list = [[loo_per_prompt[j][i] for j in range(len(loo_prompt_ids))] for i in range(len(responses))]

    scored: list[tuple[str, float]] = []
    for i, (completion, _) in enumerate(responses):
        _, frac = verify_all_constraints(completion, example.constraints)
        reward = completion_reward(
            full_logps_list[i],
            loo_logps_list[i],
            frac_satisfied=frac,
            lam=lam,
            clip_c=clip_c,
            constraint_weight=constraint_weight,
        )
        scored.append((completion, reward))
    return {
        "id": example.id,  # stable id so prep can resume without duplicating prompts
        "prompt": [{"role": "user", "content": full_inst}],
        "completions": [[{"role": "assistant", "content": text}] for text, _ in scored],
        "rewards": [reward for _, reward in scored],
    }


def _validate_row(row: dict) -> None:
    """Refuse anything off Halo's offline-GRPO schema before it reaches the trainer."""
    if "id" in row and not isinstance(row["id"], str):
        raise ValueError("offline GRPO 'id' must be a string when present")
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


def _read_train_jsonl_text(source: str, token: str | None = None) -> str:
    """Read train.jsonl text from a local path or a HF dataset repo id."""
    path = Path(source)
    if path.exists():
        return path.read_text(encoding="utf-8")
    from huggingface_hub import hf_hub_download  # lazy: only for Hub resume

    downloaded = hf_hub_download(repo_id=source, filename="train.jsonl", repo_type="dataset", token=token)
    return Path(downloaded).read_text(encoding="utf-8")


def load_done_ids(source: str, token: str | None = None) -> set[str]:
    """Example ids already present in a local train.jsonl or a HF dataset repo's train.jsonl."""
    ids: set[str] = set()
    for line in _read_train_jsonl_text(source, token).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return ids


def upload_train_jsonl(path: Path, repo_id: str, token: str | None) -> None:
    """Upload the current train.jsonl to a HF dataset repo (best-effort checkpoint)."""
    from huggingface_hub import HfApi  # lazy

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo="train.jsonl", repo_id=repo_id, repo_type="dataset")


def write_jsonl(rows: list[dict], path: Path) -> None:
    """Write offline-GRPO rows, validating each against Halo's schema first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            _validate_row(row)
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
    parser.add_argument("--ifeval_near_dup_threshold", type=float, default=0.8,
                        help="drop a training prompt when this share of its 5-grams also occur in an IFEval "
                             "prompt (near-duplicate guard, 0 disables)")
    parser.add_argument("--num_fresh_eval", type=int, default=40)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--max_prompt_tokens", type=int, default=1024,
                        help="skip train prompts whose rendered chat prompt exceeds this many tokens")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--clip_c", type=float, default=5.0)
    parser.add_argument("--constraint_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from", type=str, default="",
                        help="local train.jsonl path or HF dataset repo id to resume from (skips done prompt ids)")
    parser.add_argument("--upload_repo", type=str, default="",
                        help="HF dataset repo id to checkpoint train.jsonl to during prep")
    parser.add_argument("--upload_every", type=int, default=25,
                        help="upload train.jsonl to --upload_repo every N prompts")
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
    ifeval_ngrams = ifeval_near_dup_ngrams(ifeval_items)
    raw_if_rows = load_raw_if_multi_rows(args.if_source)
    if_examples, if_stats = select_if_examples(
        raw_if_rows,
        args.num_if_prompts,
        seed=args.seed,
        min_constraints=args.if_min_constraints,
        max_constraints=args.if_max_constraints,
        ifeval_norm=ifeval_norm,
        ifeval_ngrams=ifeval_ngrams,
        near_dup_threshold=args.ifeval_near_dup_threshold,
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

    # Stream rows to disk as they are scored so a timeout keeps the progress made so far.
    # A single pathological prompt (tokenizer error, OOM) must never kill hours of work:
    # prompts over --max_prompt_tokens are skipped up front, and any per-prompt error is
    # logged and skipped.
    train_path = args.output_dir / "train.jsonl"
    done_ids: set[str] = set()
    resume_lines: list[str] = []
    if args.resume_from:
        try:
            resume_text = _read_train_jsonl_text(args.resume_from, os.environ.get("HF_TOKEN"))
        except Exception as exc:
            # e.g. 404 because train.jsonl does not exist yet on a fresh repo: start clean
            print(f"resume_from unreadable ({exc!r}) — starting fresh", flush=True)
            resume_text = ""
        for line in resume_text.splitlines():
            if not line.strip():
                continue
            resume_lines.append(line)
            try:
                done_ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
        print(f"resuming: {len(done_ids)} prompt ids already in {args.resume_from}", flush=True)
    resumed = 0
    train_rows = len(done_ids)
    skipped_long = 0
    errored = 0
    token_env = os.environ.get("HF_TOKEN")
    with train_path.open("w", encoding="utf-8") as fh:
        for line in resume_lines:  # re-emit already-prepared rows so train.jsonl stays complete
            fh.write(line + "\n")
        for i, ex in enumerate(train_examples):
            if ex.id in done_ids:
                resumed += 1
                continue
            full_inst, _ = example_loo_prompts(ex)
            if len(tokenizer(_render_prompt(tokenizer, full_inst), add_special_tokens=False)["input_ids"]) > args.max_prompt_tokens:
                skipped_long += 1
                print(f"train prompt {i + 1}/{len(train_examples)} skipped (too long)", flush=True)
                continue
            try:
                row = build_group_row(
                    model, tokenizer, ex,
                    group_size=args.group_size, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                    lam=args.lam, clip_c=args.clip_c, constraint_weight=args.constraint_weight, device=device,
                )
            except Exception as exc:
                errored += 1
                print(f"train prompt {i + 1}/{len(train_examples)} ERROR {exc!r} — skipped", flush=True)
                continue
            if row is not None:
                _validate_row(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                train_rows += 1
                if args.upload_repo and train_rows % args.upload_every == 0:
                    try:
                        upload_train_jsonl(train_path, args.upload_repo, token_env)
                        print(f"checkpoint uploaded ({train_rows} rows)", flush=True)
                    except Exception as exc:
                        print(f"checkpoint upload failed (non-fatal): {exc!r}", flush=True)
            print(f"train prompt {i + 1}/{len(train_examples)} (rows={train_rows})", flush=True)
    if args.upload_repo:
        try:
            upload_train_jsonl(train_path, args.upload_repo, token_env)
            print("final train.jsonl uploaded", flush=True)
        except Exception as exc:
            print(f"final upload failed (non-fatal): {exc!r}", flush=True)
    print(json.dumps({"resumed": resumed, "skipped_long_prompt": skipped_long, "errored_prompts": errored}), flush=True)
    fresh = {
        "model": args.model_name_or_path,
        "seed": args.seed + 9999,
        "examples": [ex.to_dict() for ex in fresh_examples],
    }
    (args.output_dir / "fresh_eval.json").write_text(json.dumps(fresh, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "train_groups": train_rows,
                "train_examples": len(train_examples),
                "resumed": resumed,
                "skipped_long_prompt": skipped_long,
                "errored_prompts": errored,
                "fresh_eval": len(fresh_examples),
                "ifeval_eval_exported": len(ifeval_items),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
