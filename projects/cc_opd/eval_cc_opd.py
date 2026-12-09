"""One-command CC-OPD evaluation: programmatic multi-constraint instruction following on fresh items.

Scores a model on the held-out examples written by prepare_offline_grpo_data.py. Without
``--adapter_path`` it scores the base model; with it, the Halo-trained LoRA adapter. Example:

    python eval_cc_opd.py --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
        --fresh_eval /mnt/halo/cc_opd_data/fresh_eval.json
    python eval_cc_opd.py --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
        --adapter_path /mnt/halo/cc_opd_out/Qwen__Qwen3-4B-Instruct-2507_seed42/checkpoint-24 --fresh_eval ... --output_json out.json

Halo saves adapters as checkpoint-<step>/ under the run's output_dir; point --adapter_path at the
output dir or at a checkpoint-* subdir directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (  # noqa: E402
    ConstraintSpec,
    build_instruction,
    verify_all_constraints,
)


def _load_examples(path: Path) -> list[tuple[str, tuple[ConstraintSpec, ...]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples = []
    for record in payload["examples"]:
        specs = tuple(
            ConstraintSpec(kind=c["kind"], value=c["value"], clause=c["clause"]) for c in record["constraints"]
        )
        examples.append((record["query"], specs))
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a model on fresh multi-constraint instructions.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter from the Halo run; omit for base")
    parser.add_argument("--fresh_eval", type=Path, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype)
    if args.adapter_path:
        from peft import PeftModel  # noqa: PLC0415  # optional at runtime: only adapter eval loads it

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.to(device)
    model.eval()

    examples = _load_examples(args.fresh_eval)
    instruction_hits, frac_sum = 0, 0.0
    for query, specs in examples:
        instruction = build_instruction(query, specs)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        response = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        all_ok, frac = verify_all_constraints(response, specs)
        instruction_hits += int(all_ok)
        frac_sum += frac

    n = max(len(examples), 1)
    metrics = {
        "model": args.model_name_or_path,
        "adapter": args.adapter_path,
        "num_examples": len(examples),
        "instruction_accuracy": round(instruction_hits / n * 100.0, 2),
        "constraint_satisfaction": round(frac_sum / n * 100.0, 2),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
