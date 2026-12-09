"""Held-out constraint pass-rate evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constraints import Constraint, all_pass, pass_rate
from .rollouts import read_jsonl


def eval_predictions(
    data_rows: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    by_id = {r["id"]: r for r in data_rows}
    results = []
    for pred in preds:
        row = by_id[pred["id"]]
        cons = [Constraint(**c) for c in row["constraints"]]
        text = pred["text"]
        pr = pass_rate(text, cons)
        results.append(
            {
                "id": pred["id"],
                "n_constraints": len(cons),
                "pass_rate": pr,
                "all_pass": all_pass(text, cons),
                "hard": len(cons) >= 5,
            }
        )
    n = max(len(results), 1)
    hard = [r for r in results if r["hard"]]
    report = {
        "seed": seed,
        "n": len(results),
        "mean_pass_rate": sum(r["pass_rate"] for r in results) / n,
        "all_constraints_pass_rate": sum(1 for r in results if r["all_pass"]) / n,
        "hard_n": len(hard),
        "hard_mean_pass_rate": (
            sum(r["pass_rate"] for r in hard) / len(hard) if hard else None
        ),
        "hard_all_pass_rate": (
            sum(1 for r in hard if r["all_pass"]) / len(hard) if hard else None
        ),
        "results": results,
    }
    return report


def eval_from_files(
    data_path: Path,
    preds_path: Path,
    out_path: Path,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    data = read_jsonl(data_path)
    preds = read_jsonl(preds_path)
    report = eval_predictions(data, preds, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
