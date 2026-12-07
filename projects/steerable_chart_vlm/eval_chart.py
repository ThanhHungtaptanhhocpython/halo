"""Evaluate a base or post-trained VLM on programmatic deceptive charts (runs inside the public Halo image)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

# Allow importing chart_gen when launched via `python projects/steerable_chart_vlm/eval_chart.py`.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from chart_gen import generate_dataset  # noqa: E402

DEFAULT_STEER_PREFIX = "Quality: 5. Mistake: false. Speed: fast. Subtask: verify-axes-first."
ANSWER_INSTRUCTION = (
    "Read the chart carefully and answer the question. "
    "End your response with exactly one line: 'Final Answer: <value>'."
)


def _extract_candidate(text: str) -> str:
    """Strip any reasoning block and return the best final answer candidate string."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not cleaned:
        cleaned = text.strip()

    # Prefer explicit "Final Answer: ..." or \boxed{...}.
    final_matches = re.findall(r"Final\s*Answer\s*:\s*([^\n]+)", cleaned, flags=re.IGNORECASE)
    if final_matches:
        return final_matches[-1].strip()

    boxed = re.findall(r"\\boxed\{([^}]*)\}", cleaned)
    if boxed:
        return boxed[-1].strip()

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else cleaned


def _parse_number(s: str) -> float | None:
    s_clean = s.replace(",", "").replace("$", "").replace("%", "").strip()
    # Grab last signed float/int in the candidate string.
    nums = re.findall(r"[-+]?\d*\.?\d+", s_clean)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def grade_prediction(pred_text: str, sample: dict) -> tuple[bool, str]:
    """Return ``(is_correct, extracted_candidate)`` against ground-truth sample."""
    cand = _extract_candidate(pred_text)
    if sample["answer_type"] == "choice":
        target = sample["answer"].strip().lower()
        cand_lower = cand.lower()
        if target in ("increased", "decreased"):
            has_inc = "increas" in cand_lower
            has_dec = "decreas" in cand_lower
            if has_inc and not has_dec:
                return (target == "increased"), cand
            if has_dec and not has_inc:
                return (target == "decreased"), cand
        return (target in cand_lower), cand

    target_num = float(sample["answer"])
    pred_num = _parse_number(cand)
    if pred_num is None:
        return False, cand
    tol = float(sample.get("tolerance", 0.5))
    return (abs(pred_num - target_num) <= tol), cand


def load_vlm_and_processor(model_name_or_path: str):
    """Load either a full VLM checkpoint or a PEFT LoRA adapter over its declared base."""
    from peft import PeftConfig, PeftModel

    model_path = Path(model_name_or_path)
    adapter_cfg_path = model_path / "adapter_config.json"
    is_adapter = adapter_cfg_path.exists()
    base_id = model_name_or_path
    if is_adapter:
        peft_cfg = PeftConfig.from_pretrained(model_name_or_path)
        base_id = peft_cfg.base_model_name_or_path

    cfg = AutoConfig.from_pretrained(base_id)
    attn_impl = "sdpa"
    if getattr(cfg, "model_type", "") == "qwen3_5":
        attn_impl = "flash_attention_2"

    processor = AutoProcessor.from_pretrained(
        model_name_or_path if (model_path / "processor_config.json").exists() else base_id
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_name_or_path)
    model.eval()
    return model, processor


def build_prompt(question: str, steer_prefix: str) -> str:
    parts = []
    if steer_prefix:
        parts.append(steer_prefix.strip())
    parts.append(question.strip())
    parts.append(ANSWER_INSTRUCTION)
    return "\n".join(parts)


@torch.inference_mode()
def evaluate(
    model_name_or_path: str,
    manifest_path: Path,
    *,
    steer_prefix: str,
    max_new_tokens: int,
    seed: int,
    limit: int | None,
    output_json: Path | None,
    predictions_jsonl: Path | None,
) -> dict:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    samples = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        samples = samples[:limit]

    data_root = manifest_path.parent
    model, processor = load_vlm_and_processor(model_name_or_path)
    tokenizer = getattr(processor, "tokenizer", processor)
    device = next(model.parameters()).device

    correct_total = 0
    total_tokens = 0
    per_trap_correct: dict[str, int] = defaultdict(int)
    per_trap_total: dict[str, int] = defaultdict(int)
    records = []

    t0 = time.time()
    for idx, sample in enumerate(samples):
        img_path = data_root / sample["image_path"]
        pil_img = Image.open(img_path).convert("RGB")
        prompt_text = build_prompt(sample["question"], steer_prefix)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[rendered], images=[pil_img], return_tensors="pt")
        inputs = {
            k: (v.to(device=device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]

        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        gen_ids = out_ids[0, prompt_len:]
        n_gen_tokens = int(gen_ids.shape[0])
        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        ok, extracted = grade_prediction(pred_text, sample)
        trap = sample["trap_type"]
        per_trap_total[trap] += 1
        if ok:
            correct_total += 1
            per_trap_correct[trap] += 1
        total_tokens += n_gen_tokens

        records.append(
            {
                "id": sample["id"],
                "trap_type": trap,
                "question": sample["question"],
                "gold": sample["answer"],
                "extracted": extracted,
                "correct": ok,
                "gen_tokens": n_gen_tokens,
                "prediction": pred_text,
            }
        )
        if (idx + 1) % 20 == 0 or (idx + 1) == len(samples):
            acc_so_far = correct_total / (idx + 1) * 100.0
            print(f"[{idx + 1}/{len(samples)}] acc={acc_so_far:.1f}% avg_tok={total_tokens / (idx + 1):.1f}", flush=True)

    elapsed = time.time() - t0
    summary = {
        "model": model_name_or_path,
        "seed": seed,
        "steer_prefix": steer_prefix,
        "num_samples": len(samples),
        "accuracy": round(correct_total / max(len(samples), 1) * 100.0, 2),
        "avg_tokens": round(total_tokens / max(len(samples), 1), 2),
        "elapsed_sec": round(elapsed, 2),
        "per_trap_accuracy": {
            trap: round(per_trap_correct[trap] / cnt * 100.0, 2)
            for trap, cnt in sorted(per_trap_total.items())
        },
    }

    if predictions_jsonl is not None:
        predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with predictions_jsonl.open("w", encoding="utf-8") as fout:
            for rec in records:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM accuracy & token efficiency on deceptive charts.")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--manifest", type=Path, default=None, help="Existing manifest.jsonl; if omitted, generates fresh charts.")
    parser.add_argument("--fresh_dir", type=Path, default=Path("/tmp/chart_eval_fresh"))
    parser.add_argument("--num_samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--steer_prefix", type=str, default="", help="Optional steering metadata prefix.")
    parser.add_argument("--use_default_steer", action="store_true", help="Prepend the default 5-star steering prefix.")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output_json", type=Path, default=None)
    parser.add_argument("--predictions_jsonl", type=Path, default=None)
    args = parser.parse_args()

    manifest = args.manifest
    if manifest is None:
        manifest = generate_dataset(args.fresh_dir, args.num_samples, args.seed)

    steer = DEFAULT_STEER_PREFIX if args.use_default_steer else args.steer_prefix
    evaluate(
        args.model_name_or_path,
        manifest,
        steer_prefix=steer,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        limit=args.limit,
        output_json=args.output_json,
        predictions_jsonl=args.predictions_jsonl,
    )


if __name__ == "__main__":
    main()
