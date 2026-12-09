"""CLI entrypoints for the offline CC-OPD pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export_halo import export_from_scored
from .generate_data import generate_all
from .loo_score import score_rollouts_file
from .rollouts import generate_hf_rollouts, generate_mock_rollouts, read_jsonl, write_rollouts


def generate_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate multi-constraint IF data")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--eval", type=int, default=200)
    p.add_argument("--smoke", type=int, default=50)
    args = p.parse_args(argv)
    summary = generate_all(args.out, train=args.train, eval_n=args.eval, smoke=args.smoke)
    print(json.dumps(summary, indent=2))


def rollout_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Student rollouts")
    p.add_argument("--data", type=Path, default=Path("data/raw"))
    p.add_argument("--split", default="train")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--backend", choices=["mock", "hf"], default="mock")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--n-completions", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    rows = read_jsonl(args.data / f"{args.split}.jsonl")
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.backend == "mock":
        out_rows = generate_mock_rollouts(rows, n_completions=args.n_completions)
    else:
        out_rows = generate_hf_rollouts(rows, model_name=args.model, n_completions=args.n_completions)
    out = args.out or Path("data/rollouts") / f"{args.split}_{args.backend}.jsonl"
    write_rollouts(out, out_rows)
    print(json.dumps({"wrote": str(out), "n": len(out_rows)}, indent=2))


def loo_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Teacher LOO scoring")
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=["mock", "hf"], default="mock")
    p.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--lambda", dest="lambda_", type=float, default=2.0)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--verifier-weight", type=float, default=0.25)
    args = p.parse_args(argv)
    n = score_rollouts_file(
        args.rollouts,
        args.out,
        backend=args.backend,
        teacher=args.teacher,
        lambda_=args.lambda_,
        clip_c=args.clip,
        verifier_weight=args.verifier_weight,
    )
    print(json.dumps({"wrote": str(args.out), "n": n}, indent=2))


def export_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export Halo offline GRPO / SFT jsonl")
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--export-dir", type=Path, default=Path("data/exports"))
    p.add_argument("--split", required=True)
    args = p.parse_args(argv)
    summary = export_from_scored(args.scored, args.export_dir, split=args.split)
    print(json.dumps(summary, indent=2))


def eval_main(argv: list[str] | None = None) -> None:
    from .eval import eval_from_files

    p = argparse.ArgumentParser(description="Evaluate predictions on constraint pass rates")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("artifacts/eval/report.json"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    report = eval_from_files(args.data, args.preds, args.out, seed=args.seed)
    slim = {k: report[k] for k in report if k != "results"}
    print(json.dumps(slim, indent=2))
