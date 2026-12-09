from __future__ import annotations

import json
from pathlib import Path

from cc_opd.export_halo import export_from_scored, to_offline_grpo_row
from cc_opd.generate_data import generate_all
from cc_opd.loo_score import score_rollouts_file
from cc_opd.rollouts import generate_mock_rollouts, read_jsonl, write_rollouts
from cc_opd.eval import eval_predictions


def test_mock_end_to_end(tmp_path: Path):
    raw = tmp_path / "raw"
    summary = generate_all(raw, train=8, eval_n=4, smoke=4)
    assert summary["train"] == 8

    train = read_jsonl(raw / "train.jsonl")
    rolls = generate_mock_rollouts(train, n_completions=3)
    roll_path = tmp_path / "roll.jsonl"
    write_rollouts(roll_path, rolls)

    scored_path = tmp_path / "scored.jsonl"
    score_rollouts_file(roll_path, scored_path, backend="mock")
    scored = read_jsonl(scored_path)
    assert "reward" in scored[0]["completions"][0]

    export_dir = tmp_path / "exports"
    stats = export_from_scored(scored_path, export_dir, split="train")
    assert stats["offline_grpo"] == 8
    off = read_jsonl(export_dir / "offline_grpo_train.jsonl")
    row = to_offline_grpo_row(scored[0])
    assert set(row.keys()) == {"prompt", "completions", "rewards"}
    assert len(row["completions"]) == len(row["rewards"]) == 3
    assert len(off) == 8

    # Eval using first completion as preds
    preds = [{"id": r["id"], "text": r["completions"][0]["text"]} for r in scored]
    report = eval_predictions(train, preds, seed=0)
    assert 0.0 <= report["mean_pass_rate"] <= 1.0
    assert report["n"] == 8
