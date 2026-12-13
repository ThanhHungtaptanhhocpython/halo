"""One-command evaluation of a base model or a CC-OPD LoRA adapter: IFEval plus general-capability checks.

Tasks (``--tasks``, comma separated):

* ``ifeval`` — all 541 google/IFEval prompts, scored with the pure-Python verifiers in ifeval_verifiers.py
  (prompt-level strict accuracy and instruction-level accuracy).
* ``ifbench`` — allenai IFBench test (vendored verifiers under ``vendor/ifbench``); prompt-level strict accuracy.
* ``gsm8k`` — the 1,319 openai/gsm8k test problems, exact match on the final number (math regression check).
* ``mmlu`` — every 14th question of cais/mmlu ``all`` test (1,003 questions, fixed), letter match (knowledge check).
* ``fresh`` — the synthetic multi-constraint set written by prepare_offline_grpo_data.py (needs ``--fresh_eval``);
  it shares templates with the synthetic training prompts, so it is not a held-out score.

Generation samples at ``--temperature`` 0.6 / top-p 1.0 (the CC-OPD paper's eval setting) with ``--seed`` fixing
the sampling, so three seeds give three independent measurements. Every dataset is public and downloaded from
the Hub, and ``--adapter_path`` takes a local directory or a Hub id, so the command needs no token.

    python projects/cc_opd/eval_cc_opd.py --model_name_or_path mistralai/Ministral-3-3B-Instruct-2512-BF16 \
        --adapter_path <hub id or dir> --seed 0 --output_json eval.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (  # noqa: E402
    ConstraintSpec,
    build_instruction,
    verify_all_constraints,
)
from if_data import load_ifeval_items  # noqa: E402
from ifeval_verifiers import verify_instruction_list  # noqa: E402
from model_io import load_lm  # noqa: E402

MMLU_STRIDE = 14
_LETTERS = "ABCD"
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _resolve_adapter_path(adapter_path: str) -> str:
    """A local run dir resolves to its newest checkpoint-*; a Hub id passes through."""
    path = Path(adapter_path)
    if path.is_dir() and not (path / "adapter_config.json").exists():
        checkpoints = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not checkpoints:
            raise RuntimeError(f"{adapter_path} has no adapter_config.json and no checkpoint-* subdir")
        return str(checkpoints[-1])
    return adapter_path


def _generate_batch(model, tokenizer, instructions: list[str], args, max_new_tokens: int) -> list[str]:
    """Decode every instruction, ``args.batch_size`` at a time, longest prompts first; returns input order."""
    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": inst}], tokenize=False, add_generation_prompt=True)
        for inst in instructions
    ]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    responses: list[str] = [""] * len(prompts)
    tokenizer.padding_side = "left"
    sampling = {"do_sample": True, "temperature": args.temperature, "top_p": args.top_p} if args.temperature > 0 else {
        "do_sample": False
    }
    for start in range(0, len(order), args.batch_size):
        idx = order[start : start + args.batch_size]
        inputs = tokenizer(
            [prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **sampling
            )
        prompt_len = inputs["input_ids"].shape[1]
        for row, i in enumerate(idx):
            responses[i] = tokenizer.decode(out_ids[row, prompt_len:], skip_special_tokens=True)
        print(f"generated {min(start + args.batch_size, len(order))}/{len(order)}", flush=True)
    return responses


def _limit(rows: list, limit: int) -> list:
    return rows[:limit] if limit else rows


def _score_ifeval(model, tokenizer, args) -> dict:
    source = str(args.ifeval_json) if args.ifeval_json else "google/IFEval"
    items = _limit(load_ifeval_items(source), args.limit)
    responses = _generate_batch(model, tokenizer, [it["prompt"] for it in items], args, args.max_new_tokens)
    strict_hits, frac_sum, unsupported = 0, 0.0, 0
    per_type: Counter = Counter()
    per_type_ok: Counter = Counter()
    samples = []
    for item, response in zip(items, responses):
        all_ok, frac, details = verify_instruction_list(response, item["instruction_id_list"], item["kwargs"])
        strict_hits += int(all_ok)
        frac_sum += frac
        samples.append({"key": item.get("key"), "prompt": item["prompt"], "response": response, "strict_pass": all_ok})
        for instruction_id, ok in details.items():
            per_type[instruction_id] += 1
            if ok is None:
                unsupported += 1
            elif ok:
                per_type_ok[instruction_id] += 1
    n = max(len(items), 1)
    return {
        "num_prompts": len(items),
        "prompt_strict_accuracy": round(strict_hits / n * 100.0, 2),
        "instruction_accuracy": round(frac_sum / n * 100.0, 2),
        "unsupported_instructions": unsupported,
        "per_type": {
            k: {"n": per_type[k], "pass": per_type_ok[k], "acc": round(per_type_ok[k] / per_type[k] * 100.0, 1)}
            for k in sorted(per_type)
        },
        "samples": samples,
    }


def _score_ifbench(model, tokenizer, args) -> dict:
    from ifbench_score import DEFAULT_IFEVAL_TEST, load_ifbench_items, score_ifbench_responses

    path = Path(args.ifbench_json) if getattr(args, "ifbench_json", None) else DEFAULT_IFEVAL_TEST
    items = _limit(load_ifbench_items(path), args.limit)
    responses = _generate_batch(model, tokenizer, [it["prompt"] for it in items], args, args.max_new_tokens)
    return score_ifbench_responses(items, responses, loose=bool(getattr(args, "ifbench_loose", False)))


def _gsm8k_answer(text: str) -> str | None:
    tail = text.split("####")[-1] if "####" in text else text
    numbers = _NUMBER_RE.findall(tail)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else None


def _score_gsm8k(model, tokenizer, args) -> dict:
    rows = _limit(list(load_dataset("openai/gsm8k", "main", split="test")), args.limit)
    prompts = [
        f"{row['question']}\n\nSolve the problem step by step. End with a final line of the form '#### <number>'."
        for row in rows
    ]
    responses = _generate_batch(model, tokenizer, prompts, args, 768)
    hits = 0
    for row, response in zip(rows, responses):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        pred = _gsm8k_answer(response)
        hits += int(pred is not None and float(pred) == float(gold))
    return {"num_problems": len(rows), "accuracy": round(hits / max(len(rows), 1) * 100.0, 2)}


def _mmlu_letter(text: str) -> str | None:
    match = re.search(r"\b([ABCD])\b", text.strip().upper())
    return match.group(1) if match else None


def _score_mmlu(model, tokenizer, args) -> dict:
    rows = list(load_dataset("cais/mmlu", "all", split="test"))[::MMLU_STRIDE]
    rows = _limit(rows, args.limit)
    prompts = [
        "The following is a multiple choice question about {subject}.\n\n{question}\n{options}\n\n"
        "Answer with only the letter (A, B, C or D) of the correct option.".format(
            subject=row["subject"].replace("_", " "),
            question=row["question"],
            options="\n".join(f"{_LETTERS[i]}. {choice}" for i, choice in enumerate(row["choices"])),
        )
        for row in rows
    ]
    responses = _generate_batch(model, tokenizer, prompts, args, 16)
    hits = sum(int(_mmlu_letter(resp) == _LETTERS[row["answer"]]) for row, resp in zip(rows, responses))
    return {"num_questions": len(rows), "accuracy": round(hits / max(len(rows), 1) * 100.0, 2)}


def _load_fresh(path: Path) -> list[tuple[str, tuple[ConstraintSpec, ...]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        (
            record["query"],
            tuple(ConstraintSpec(kind=c["kind"], value=c["value"], clause=c["clause"]) for c in record["constraints"]),
        )
        for record in payload["examples"]
    ]


def _score_fresh(model, tokenizer, args) -> dict:
    if args.fresh_eval is None:
        raise SystemExit("task 'fresh' needs --fresh_eval")
    examples = _limit(_load_fresh(args.fresh_eval), args.limit)
    responses = _generate_batch(
        model, tokenizer, [build_instruction(q, specs) for q, specs in examples], args, args.max_new_tokens
    )
    hits, frac_sum = 0, 0.0
    for (_, specs), response in zip(examples, responses):
        all_ok, frac = verify_all_constraints(response, specs)
        hits += int(all_ok)
        frac_sum += frac
    n = max(len(examples), 1)
    return {
        "num_examples": len(examples),
        "instruction_accuracy": round(hits / n * 100.0, 2),
        "constraint_satisfaction": round(frac_sum / n * 100.0, 2),
    }


_TASKS = {
    "ifeval": _score_ifeval,
    "ifbench": _score_ifbench,
    "gsm8k": _score_gsm8k,
    "mmlu": _score_mmlu,
    "fresh": _score_fresh,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a base model or a CC-OPD adapter on IFEval and general checks.")
    parser.add_argument("--model_name_or_path", type=str, default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter dir or Hub id; omit for the base")
    parser.add_argument("--tasks", type=str, default="ifeval,gsm8k,mmlu", help=f"comma separated, of {sorted(_TASKS)}")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6, help="0 = greedy")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="IFEval and fresh response budget")
    parser.add_argument("--batch_size", type=int, default=32, help="prompts decoded together")
    parser.add_argument("--limit", type=int, default=0, help="first N items per task (0 = all); for smoke tests")
    parser.add_argument("--ifeval_json", type=Path, default=None, help="local IFEval export; default google/IFEval")
    parser.add_argument("--ifbench_json", type=Path, default=None, help="IFBench_test.jsonl; default projects/cc_opd/data/")
    parser.add_argument("--ifbench_loose", action="store_true", help="use IFBench loose scorer instead of strict")
    parser.add_argument("--fresh_eval", type=Path, default=None, help="fresh_eval.json from the prep step")
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = sorted(set(tasks) - set(_TASKS))
    if unknown:
        parser.error(f"unknown tasks {unknown}; choose from {sorted(_TASKS)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_lm(args.model_name_or_path, dtype)
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, _resolve_adapter_path(args.adapter_path))
    model.to(device)
    model.eval()

    metrics: dict = {
        "model": args.model_name_or_path,
        "adapter": args.adapter_path,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
    }
    for task in tasks:
        torch.manual_seed(args.seed)
        metrics[task] = _TASKS[task](model, tokenizer, args)
        summary = {k: v for k, v in metrics[task].items() if k not in ("samples", "per_type")}
        print(json.dumps({task: summary}, ensure_ascii=False), flush=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
