"""General-capability spot check: does post-training cost knowledge or math?

Two public, token-free sets, a few hundred items each is too slow for a spot check, so we take the
first ``--limit`` of each: openai/gsm8k (grade-school math, ``#### <answer>`` extraction) and
cais/mmlu (four-way knowledge questions, single-letter answer). Same decoder settings as the judged
eval (``--batch_size``, greedy), so base and adapter are compared on one ruler.

Usage:
  python projects/cc_opd/general_check.py --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
      --adapter_path ThanhHung2234/ccopd-qwen3-4b-3ep-h200 --limit 100 --batch_size 16 --output_json /tmp/gen.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_cc_opd import _generate_batch, _resolve_adapter_path  # noqa: E402

LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")


def extract_final_number(text: str) -> str:
    """The ``#### <n>`` answer if present, else the last number in the text (commas stripped)."""
    matches = re.findall(r"####\s*([-+]?[0-9][0-9,\.]*)", text)
    if matches:
        return _normalize_number(matches[-1])
    numbers = re.findall(r"[-+]?[0-9][0-9,\.]*", text)
    return _normalize_number(numbers[-1]) if numbers else ""


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return str(int(value)) if value.is_integer() else f"{value:g}"


def score_math(response: str, gold: str) -> bool:
    """Both sides go through the same extractor: gsm8k gold carries the full worked solution."""
    predicted = extract_final_number(response)
    expected = extract_final_number(gold)
    return predicted != "" and expected != "" and predicted == expected


def extract_choice(response: str, n_choices: int) -> str:
    """First ``answer is X``/bare letter mention inside the allowed range; '' when nothing parses."""
    allowed = set(LETTERS[:n_choices])
    for pattern in (r"answer\s*(?:is|:)?\s*\(?([A-J])\)?", r"^\s*\(?([A-J])\)?[\.\):]?\s*$"):
        for match in re.finditer(pattern, response, flags=re.IGNORECASE | re.MULTILINE):
            letter = match.group(1).upper()
            if letter in allowed:
                return letter
    for match in re.finditer(r"\b([A-J])\b", response.upper()):
        if match.group(1) in allowed:
            return match.group(1)
    return ""


def score_choice(response: str, gold_index: int, n_choices: int) -> bool:
    return extract_choice(response, n_choices) == LETTERS[gold_index]


def format_math(question: str) -> str:
    return (
        f"{question.strip()}\n\nShow your reasoning, then end with a line of the form: #### <answer>"
    )


def format_choice(question: str, choices: list[str]) -> str:
    options = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(choices))
    return f"{question.strip()}\n\n{options}\n\nAnswer with a single letter."


def _load_sets(limit: int) -> tuple[list[tuple[str, str]], list[tuple[str, str, int, int]]]:
    from datasets import load_dataset  # noqa: PLC0415  # lazy: CPU tests never import it

    math_items: list[tuple[str, str]] = []
    if limit > 0:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for row in ds.select(range(min(limit, len(ds)))):
            math_items.append((format_math(row["question"]), row["answer"]))
        mmlu = load_dataset("cais/mmlu", "all", split="test")
        choice_items: list[tuple[str, str, int, int]] = []
        for row in mmlu.select(range(min(limit, len(mmlu)))):
            choices = list(row["choices"])
            choice_items.append((format_choice(row["question"], choices), row["answer"], len(choices), int(row["answer"])))
        return math_items, choice_items
    return [], []


def main() -> None:
    parser = argparse.ArgumentParser(description="Spot-check general capability: gsm8k math + mmlu knowledge.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--limit", type=int, default=100, help="items per set (0 = skip the sets)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", type=str, default="", help="name used in the uploaded file")
    parser.add_argument("--upload_repo", type=str, default="", help="dataset repo to publish the json to")
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype)
    if args.adapter_path:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, _resolve_adapter_path(args.adapter_path))
        model = model.merge_and_unload()
    model.to(device)
    model.eval()

    math_items, choice_items = _load_sets(args.limit)
    metrics: dict = {"model": args.model_name_or_path, "adapter": args.adapter_path,
                     "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens, "seed": args.seed}

    if math_items:
        t0 = time.time()
        responses = _generate_batch(
            model, tokenizer, [prompt for prompt, _ in math_items], args.max_new_tokens, device,
            batch_size=args.batch_size,
        )
        correct = sum(score_math(resp, gold) for resp, (_, gold) in zip(responses, math_items))
        metrics["gsm8k"] = {"n": len(math_items), "accuracy": round(correct / len(math_items) * 100.0, 2),
                            "seconds": round(time.time() - t0, 1)}
        print(f"gsm8k {correct}/{len(math_items)} = {metrics['gsm8k']['accuracy']}%", flush=True)

    if choice_items:
        t0 = time.time()
        responses = _generate_batch(
            model, tokenizer, [prompt for prompt, _, _, _ in choice_items], args.max_new_tokens, device,
            batch_size=args.batch_size,
        )
        correct = sum(score_choice(resp, gold, n) for resp, (_, _, n, gold) in zip(responses, choice_items))
        metrics["mmlu"] = {"n": len(choice_items), "accuracy": round(correct / len(choice_items) * 100.0, 2),
                           "seconds": round(time.time() - t0, 1)}
        print(f"mmlu {correct}/{len(choice_items)} = {metrics['mmlu']['accuracy']}%", flush=True)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.upload_repo and args.output_json:
        try:
            from huggingface_hub import HfApi  # noqa: PLC0415

            name = f"general_check_{args.label or 'run'}.json"
            HfApi().upload_file(path_or_fileobj=str(args.output_json), path_in_repo=name,
                                repo_id=args.upload_repo, repo_type="dataset")
            print(f"uploaded {name} to {args.upload_repo}", flush=True)
        except Exception as exc:  # never fatal
            print(f"upload failed: {exc!r}", flush=True)


if __name__ == "__main__":
    main()
