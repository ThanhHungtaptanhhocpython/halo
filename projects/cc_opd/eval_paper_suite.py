"""Paper-suite eval beyond IFEval: IFBench (official) + LLM-judged benches via Mistral.

Benches: ifbench, muldimif, cfbench, complexbench, infobench, followbench.
Paper protocol (Appendix A.6): T=0.6, top_p=1.0, mean over 3 samples. Default here is
``--n_samples 1`` at T=0.6. LLM-judged benches use ``MISTRAL_API_KEY`` + ``--judge_model``
(default mistral-medium-latest) — not the paper's GPT-4o / gpt-5.4-mini judges.

Omit ``--adapter_path`` to score the base model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mistral_api import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_WORKERS,
    judge_constraints_many,
)


def _ifbench_mod():
    from ifbench_score import (  # noqa: PLC0415
        DEFAULT_IFEVAL_TEST,
        load_ifbench_items,
        score_ifbench_responses,
    )

    return DEFAULT_IFEVAL_TEST, load_ifbench_items, score_ifbench_responses

DATA = _HERE / "data"
CACHE = Path(os.environ.get("CC_OPD_BENCH_CACHE", "/tmp/cc_opd_benches"))


def _limit(rows: list, limit: int) -> list:
    return rows[:limit] if limit else rows


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"download {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def _load_muldimif(limit: int) -> list[dict]:
    path = _download(
        "https://raw.githubusercontent.com/Junjie-Ye/MulDimIF/main/Data/test.json",
        CACHE / "muldimif_test.json",
    )
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for row in rows:
        prompt = row["conversations"][0]["content"]
        constraints = [c[-1] if isinstance(c, list) else str(c) for c in row.get("constraints", [])]
        out.append(
            {
                "id": row.get("id"),
                "prompt": prompt,
                "constraints": constraints,
                "difficulty": row.get("difficulty"),
            }
        )
    return _limit(out, limit)


def _load_cfbench(limit: int) -> list[dict]:
    path = _download(
        "https://raw.githubusercontent.com/PKU-Baichuan-MLSystemLab/CFBench/main/data/cfbench_data.json",
        CACHE / "cfbench_data.json",
    )
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for row in rows:
        constraints = []
        for crit in row.get("criteria") or []:
            if isinstance(crit, list) and crit:
                constraints.append(str(crit[0]))
            else:
                constraints.append(str(crit))
        out.append(
            {
                "id": row.get("idx"),
                "prompt": row["prompt"],
                "constraints": constraints,
                "split": row.get("split"),
            }
        )
    return _limit(out, limit)


def _load_complexbench(limit: int) -> list[dict]:
    """ComplexBench: English instruction + scoring questions as checklist constraints."""
    path = _download(
        "https://raw.githubusercontent.com/thu-coai/ComplexBench/main/data/data_final.json",
        CACHE / "complexbench_data_final.json",
    )
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for row in rows:
        prompt = row.get("instruction_en") or row.get("instruction") or ""
        constraints = []
        for q in row.get("scoring_questions") or []:
            text = q.get("question_en") or q.get("question")
            if text:
                constraints.append(str(text))
        if not prompt or not constraints:
            continue
        out.append(
            {
                "id": row.get("main_id"),
                "prompt": prompt,
                "constraints": constraints,
                "category": row.get("category"),
            }
        )
    return _limit(out, limit)


def _load_json_or_jsonl(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _load_infobench(limit: int) -> list[dict]:
    """InfoBench / InFoBench: instruction (+ optional input) + decomposed_questions."""
    path = _download(
        "https://huggingface.co/datasets/kqsong/InFoBench/resolve/main/InfoBench.json",
        CACHE / "InfoBench.json",
    )
    rows = _load_json_or_jsonl(path)
    out = []
    for row in rows:
        instruction = row.get("instruction") or ""
        extra = (row.get("input") or "").strip()
        prompt = f"{instruction}\n\nInput:\n{extra}" if extra else instruction
        constraints = [str(q) for q in (row.get("decomposed_questions") or []) if q]
        if not prompt or not constraints:
            continue
        out.append(
            {
                "id": row.get("id"),
                "prompt": prompt,
                "constraints": constraints,
                "subset": row.get("subset"),
            }
        )
    return _limit(out, limit)


def _load_followbench(limit: int) -> list[dict]:
    """FollowBench (English): level>=1 instructions; checklist = follow all stated constraints.

    Official FollowBench uses constraint-evolution LLM prompts; we use a simplified
    single-instruction checklist suitable for ``judge_constraints``.
    """
    names = (
        "content_constraints.json",
        "situation_constraints.json",
        "style_constraints.json",
        "format_constraints.json",
        "example_constraints.json",
        "mixed_constraints.json",
    )
    out = []
    for name in names:
        path = _download(
            f"https://huggingface.co/datasets/YuxinJiang/FollowBench/resolve/main/data_en/{name}",
            CACHE / f"followbench_{name}",
        )
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            level = int(row.get("level") or 0)
            if level < 1:
                continue
            prompt = row.get("instruction") or ""
            if not prompt.strip():
                continue
            out.append(
                {
                    "id": f"{row.get('category')}-{row.get('example_id')}-L{level}",
                    "prompt": prompt,
                    "constraints": [
                        "The response fully satisfies every fine-grained constraint stated in the user instruction.",
                    ],
                    "category": row.get("category"),
                    "level": level,
                }
            )
    return _limit(out, limit)


def _mean_sample_responses(model, tokenizer, prompts: list[str], args, max_new: int) -> list[list[str]]:
    """Generate ``n_samples`` completions per prompt (one list per sample index)."""
    import torch  # noqa: PLC0415
    from eval_cc_opd import _generate_batch  # noqa: PLC0415

    all_samples: list[list[str]] = []
    for s in range(args.n_samples):
        torch.manual_seed(args.seed + s)
        all_samples.append(_generate_batch(model, tokenizer, prompts, args, max_new))
    return all_samples


def _ifbench_items(args) -> list[dict]:
    default_path, load_ifbench_items, _ = _ifbench_mod()
    path = Path(args.ifbench_json) if args.ifbench_json else default_path
    return _limit(load_ifbench_items(path), args.limit)


def _generate_ifbench(model, tokenizer, args) -> dict:
    items = _ifbench_items(args)
    prompts = [it["prompt"] for it in items]
    sample_lists = _mean_sample_responses(model, tokenizer, prompts, args, args.max_new_tokens)
    return {
        "num_prompts": len(items),
        "n_samples": args.n_samples,
        "per_sample_responses": sample_lists,
        "samples": [
            {"prompt": it["prompt"], "response": sample_lists[0][i]} for i, it in enumerate(items)
        ],
    }


def _generate_llm_bench(rows: list[dict], model, tokenizer, args) -> dict:
    prompts = [r["prompt"] for r in rows]
    sample_lists = _mean_sample_responses(model, tokenizer, prompts, args, args.max_new_tokens)
    return {
        "num_prompts": len(rows),
        "n_samples": args.n_samples,
        "per_sample_responses": sample_lists,
        "samples": [
            {
                "id": row.get("id"),
                "prompt": row["prompt"],
                "response": sample_lists[0][i],
                "constraints": row["constraints"],
            }
            for i, row in enumerate(rows)
        ],
    }


def _score_ifbench_from_gens(task_blob: dict, args) -> dict:
    items = _ifbench_items(args)
    sample_lists = task_blob.get("per_sample_responses")
    if not sample_lists:
        sample_lists = [[s["response"] for s in task_blob.get("samples") or []]]
    if len(sample_lists[0]) != len(items):
        raise SystemExit(
            f"ifbench gens length {len(sample_lists[0])} != items {len(items)}; "
            "use the same --ifbench_json / --limit as generation"
        )
    per_sample = []
    first_samples = None
    _, _, score_ifbench_responses = _ifbench_mod()
    for responses in sample_lists:
        scored = score_ifbench_responses(items, responses, loose=args.ifbench_loose)
        if first_samples is None and args.keep_samples:
            first_samples = scored.get("samples")
        per_sample.append(
            {
                "prompt_strict_accuracy": scored["prompt_strict_accuracy"],
                "instruction_accuracy": scored["instruction_accuracy"],
            }
        )
    out = {
        "num_prompts": len(items),
        "n_samples": len(sample_lists),
        "per_sample": per_sample,
        "prompt_strict_accuracy": round(
            sum(s["prompt_strict_accuracy"] for s in per_sample) / max(len(per_sample), 1), 2
        ),
        "instruction_accuracy": round(
            sum(s["instruction_accuracy"] for s in per_sample) / max(len(per_sample), 1), 2
        ),
    }
    if first_samples is not None:
        out["samples"] = first_samples
    return out


def _score_llm_bench_from_gens(name: str, task_blob: dict, args) -> dict:
    samples = task_blob.get("samples") or []
    sample_lists = task_blob.get("per_sample_responses")
    if not sample_lists:
        sample_lists = [[s["response"] for s in samples]]
    sample_accs = []
    detail_rows = []
    for sample_i, responses in enumerate(sample_lists):
        if len(responses) != len(samples):
            raise SystemExit(f"{name}: responses {len(responses)} != samples {len(samples)}")
        judge_rows = [
            {
                "prompt": samples[i]["prompt"],
                "response": responses[i],
                "constraints": samples[i]["constraints"],
            }
            for i in range(len(samples))
        ]
        judged_list = judge_constraints_many(
            judge_rows, model=args.judge_model, workers=args.judge_workers
        )
        hits = 0
        for i, (row, judged) in enumerate(zip(samples, judged_list)):
            hits += int(judged["all_pass"])
            if args.keep_samples and sample_i == 0:
                detail_rows.append(
                    {
                        "id": row.get("id"),
                        "prompt": row["prompt"],
                        "response": responses[i],
                        "constraints": row["constraints"],
                        "all_pass": judged["all_pass"],
                        "per_constraint": judged["per_constraint"],
                        "parse_error": judged.get("parse_error", False),
                    }
                )
            print(
                json.dumps(
                    {
                        name: {
                            "sample": sample_i,
                            "id": row.get("id"),
                            "all_pass": judged["all_pass"],
                            "parse_error": judged.get("parse_error", False),
                        }
                    }
                ),
                flush=True,
            )
        acc = round(hits / max(len(samples), 1) * 100.0, 2)
        sample_accs.append(acc)
        print(json.dumps({name: {"sample": sample_i, "instruction_accuracy": acc}}), flush=True)
    out = {
        "num_prompts": len(samples),
        "n_samples": len(sample_lists),
        "judge_model": args.judge_model,
        "judge_workers": args.judge_workers,
        "instruction_accuracy": round(sum(sample_accs) / max(len(sample_accs), 1), 2),
        "per_sample_instruction_accuracy": sample_accs,
        "note": "Mistral LLM judge; not the paper GPT-4o / gpt-5.4-mini official scorer",
    }
    if args.keep_samples:
        out["samples"] = detail_rows
    return out


_LOADERS = {
    "ifbench": None,
    "muldimif": _load_muldimif,
    "cfbench": _load_cfbench,
    "complexbench": _load_complexbench,
    "infobench": _load_infobench,
    "followbench": _load_followbench,
}

DEFAULT_TASKS = "ifbench,muldimif,cfbench,complexbench,infobench,followbench"


def _meta(args) -> dict:
    return {
        "model": args.model_name_or_path,
        "adapter": args.adapter_path,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n_samples": args.n_samples,
        "judge_model": args.judge_model,
    }


def _run_generate(args, tasks: list[str]) -> dict:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    from eval_cc_opd import _resolve_adapter_path  # noqa: PLC0415
    from model_io import load_lm  # noqa: PLC0415

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_lm(args.model_name_or_path, dtype)
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, _resolve_adapter_path(args.adapter_path))
    model.to(device)
    model.eval()

    out = {**_meta(args), "mode": "generations", "tasks": {}}
    for task in tasks:
        torch.manual_seed(args.seed)
        if task == "ifbench":
            blob = _generate_ifbench(model, tokenizer, args)
        else:
            blob = _generate_llm_bench(_LOADERS[task](args.limit), model, tokenizer, args)
        out["tasks"][task] = blob
        print(json.dumps({task: {"num_prompts": blob["num_prompts"], "mode": "generations"}}), flush=True)
    return out


def _run_score(args, tasks: list[str]) -> dict:
    gens_path = args.generations_json
    if gens_path is None:
        raise SystemExit("--mode score requires --generations_json")
    gens = json.loads(Path(gens_path).read_text(encoding="utf-8"))
    task_blobs = gens.get("tasks") or {}
    metrics = {
        **_meta(args),
        "mode": "scored",
        "generations_json": str(gens_path),
        "model": gens.get("model", args.model_name_or_path),
        "adapter": gens.get("adapter", args.adapter_path),
        "seed": gens.get("seed", args.seed),
        "temperature": gens.get("temperature", args.temperature),
        "top_p": gens.get("top_p", args.top_p),
        "n_samples": gens.get("n_samples", args.n_samples),
    }
    for task in tasks:
        if task not in task_blobs:
            raise SystemExit(f"task {task!r} missing from generations file {gens_path}")
        if task == "ifbench":
            metrics[task] = _score_ifbench_from_gens(task_blobs[task], args)
        else:
            metrics[task] = _score_llm_bench_from_gens(task, task_blobs[task], args)
        summary = {k: v for k, v in metrics[task].items() if k != "samples"}
        print(json.dumps({task: summary}, ensure_ascii=False), flush=True)
    return metrics


def _run_full(args, tasks: list[str]) -> dict:
    gens = _run_generate(args, tasks)
    # score in-memory without rewriting the gens file
    tmp = {**gens}
    metrics = {
        **_meta(args),
        "mode": "full",
    }
    for task in tasks:
        blob = tmp["tasks"][task]
        if task == "ifbench":
            metrics[task] = _score_ifbench_from_gens(blob, args)
        else:
            metrics[task] = _score_llm_bench_from_gens(task, blob, args)
        summary = {k: v for k, v in metrics[task].items() if k != "samples"}
        print(json.dumps({task: summary}, ensure_ascii=False), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="CC-OPD paper-suite eval (IFBench + Mistral-judged benches)")
    parser.add_argument("--model_name_or_path", type=str, default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="LoRA Hub id or dir; omit to evaluate the base model only",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("full", "generate", "score"),
        default="full",
        help="full=gen+judge; generate=GPU only (upload .gens.json); score=local judge from gens",
    )
    parser.add_argument("--generations_json", type=Path, default=None, help="input for --mode score")
    parser.add_argument("--tasks", type=str, default=DEFAULT_TASKS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--n_samples", type=int, default=1, help="paper uses 3; mean accuracy across samples")
    parser.add_argument("--ifbench_json", type=Path, default=None)
    parser.add_argument("--ifbench_loose", action="store_true")
    parser.add_argument("--judge_model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge_workers", type=int, default=DEFAULT_JUDGE_WORKERS)
    parser.add_argument("--keep_samples", action="store_true")
    parser.add_argument("--output_json", type=Path, default=None)
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = sorted(set(tasks) - set(_LOADERS))
    if unknown:
        parser.error(f"unknown tasks {unknown}; choose from {sorted(_LOADERS)}")

    if args.mode == "generate":
        payload = _run_generate(args, tasks)
    elif args.mode == "score":
        payload = _run_score(args, tasks)
    else:
        payload = _run_full(args, tasks)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
