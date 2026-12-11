"""One-command CC-OPD evaluation: fresh multi-constraint items and/or google/IFEval.

Two independent eval modes, combinable in one run:

* ``--fresh_eval fresh_eval.json`` — held-out synthetic multi-constraint examples written by
  prepare_offline_grpo_data.py (seed + 9999), scored with the programmatic verifiers in
  constraints.py.
* ``--ifeval_json ifeval_eval.json`` — the google/IFEval benchmark, exported locally by the
  prep step, scored with the pure-Python verifiers in ifeval_verifiers.py. Reading the local
  export means the judges' rerun needs no HF token.

Without ``--adapter_path`` the base model is scored; with it, the Halo-trained LoRA adapter.
Example:

    python eval_cc_opd.py --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
        --fresh_eval /mnt/halo/cc_opd_data/fresh_eval.json --ifeval_json /mnt/halo/cc_opd_data/ifeval_eval.json
    python eval_cc_opd.py --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
        --adapter_path /mnt/halo/cc_opd_out/.../checkpoint-24 --fresh_eval ... --ifeval_json ... --output_json out.json

Halo saves adapters as checkpoint-<step>/ under the run's output_dir; point --adapter_path at the
output dir or at a checkpoint-* subdir directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (  # noqa: E402
    ConstraintSpec,
    build_instruction,
    verify_all_constraints,
)
from ifeval_verifiers import verify_instruction_list  # noqa: E402
from model_io import load_lm  # noqa: E402


def _load_examples(path: Path) -> list[tuple[str, tuple[ConstraintSpec, ...]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples = []
    for record in payload["examples"]:
        specs = tuple(
            ConstraintSpec(kind=c["kind"], value=c["value"], clause=c["clause"]) for c in record["constraints"]
        )
        examples.append((record["query"], specs))
    return examples


def _load_ifeval_items(path: Path) -> list[tuple[str, list[str], list[dict]]]:
    """Load the local google/IFEval export written by prepare_offline_grpo_data.py."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("items", payload if isinstance(payload, list) else [])
    return [
        (item["prompt"], list(item.get("instruction_id_list", [])), list(item.get("kwargs", [])))
        for item in items
    ]


def _resolve_adapter_path(adapter_path: str) -> str:
    """Halo saves adapters as checkpoint-<step>/ under output_dir; resolve the newest one."""
    path = Path(adapter_path)
    if path.is_dir() and not (path / "adapter_config.json").exists():
        checkpoints = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not checkpoints:
            raise RuntimeError(f"{adapter_path} has no adapter_config.json and no checkpoint-* subdir")
        return str(checkpoints[-1])
    return adapter_path


def _generate_batch(
    model, tokenizer, instructions: list[str], max_new_tokens: int, device: torch.device, batch_size: int
) -> list[str]:
    """Greedy-decode every instruction, ``batch_size`` at a time, longest prompts first; returns input order."""
    prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": inst}], tokenize=False, add_generation_prompt=True)
        for inst in instructions
    ]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    responses: list[str] = [""] * len(prompts)
    tokenizer.padding_side = "left"
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        inputs = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        prompt_len = inputs["input_ids"].shape[1]
        for row, i in enumerate(idx):
            responses[i] = tokenizer.decode(out_ids[row, prompt_len:], skip_special_tokens=True)
        print(f"generated {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return responses


def _score_fresh(model, tokenizer, examples, max_new_tokens: int, device: torch.device, batch_size: int) -> dict:
    instruction_hits, frac_sum = 0, 0.0
    instructions = [build_instruction(query, specs) for query, specs in examples]
    responses = _generate_batch(model, tokenizer, instructions, max_new_tokens, device, batch_size)
    for (_, specs), response in zip(examples, responses):
        all_ok, frac = verify_all_constraints(response, specs)
        instruction_hits += int(all_ok)
        frac_sum += frac
    n = max(len(examples), 1)
    return {
        "num_examples": len(examples),
        "instruction_accuracy": round(instruction_hits / n * 100.0, 2),
        "constraint_satisfaction": round(frac_sum / n * 100.0, 2),
    }


def _score_ifeval(model, tokenizer, items, max_new_tokens: int, device: torch.device, batch_size: int) -> dict:
    strict_hits, frac_sum = 0, 0.0
    per_type: Counter = Counter()
    per_type_ok: Counter = Counter()
    unsupported = 0
    responses = _generate_batch(model, tokenizer, [prompt for prompt, _, _ in items], max_new_tokens, device, batch_size)
    samples = []
    for (prompt, ids, kws), response in zip(items, responses):
        all_ok, frac, details = verify_instruction_list(response, ids, kws)
        strict_hits += int(all_ok)
        frac_sum += frac
        samples.append({"prompt": prompt, "response": response, "strict_pass": all_ok})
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on fresh multi-constraint items and/or google/IFEval.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter from the Halo run; omit for base")
    parser.add_argument("--fresh_eval", type=Path, default=None, help="fresh_eval.json from the prep step")
    parser.add_argument("--ifeval_json", type=Path, default=None,
                        help="local google/IFEval export (ifeval_eval.json) — no HF token needed")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=32, help="prompts decoded together")
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()
    if args.fresh_eval is None and args.ifeval_json is None:
        parser.error("pass at least one of --fresh_eval / --ifeval_json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_lm(args.model_name_or_path, dtype)
    if args.adapter_path:
        from peft import PeftModel  # noqa: PLC0415  # optional at runtime: only adapter eval loads it

        model = PeftModel.from_pretrained(model, _resolve_adapter_path(args.adapter_path))
    model.to(device)
    model.eval()

    metrics: dict = {"model": args.model_name_or_path, "adapter": args.adapter_path}
    if args.fresh_eval is not None:
        metrics["fresh_eval"] = _score_fresh(
            model, tokenizer, _load_examples(args.fresh_eval), args.max_new_tokens, device, args.batch_size
        )
    if args.ifeval_json is not None:
        metrics["ifeval"] = _score_ifeval(
            model, tokenizer, _load_ifeval_items(args.ifeval_json), args.max_new_tokens, device, args.batch_size
        )
    print(json.dumps({k: v for k, v in metrics.items() if k != "ifeval"} | {
        "ifeval": {k: v for k, v in metrics.get("ifeval", {}).items() if k not in ("samples", "per_type")}
    }, indent=2, ensure_ascii=False))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
