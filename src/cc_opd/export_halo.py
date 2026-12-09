"""Export scored rollouts to Halo offline GRPO / SFT jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .prompts import SYSTEM_PROMPT
from .rollouts import read_jsonl


def to_offline_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    prompt = [
        {"role": "system", "content": row.get("system_prompt", SYSTEM_PROMPT)},
        {"role": "user", "content": row["instruction"]},
    ]
    completions: list[list[dict[str, str]]] = []
    rewards: list[float] = []
    for comp in row["completions"]:
        completions.append([{"role": "assistant", "content": comp["text"]}])
        rewards.append(float(comp.get("reward", comp.get("pass_rate", 0.0))))
    return {"prompt": prompt, "completions": completions, "rewards": rewards}


def to_sft_rows(row: dict[str, Any], *, min_pass_rate: float = 0.99) -> list[dict[str, Any]]:
    """Best completions that fully/nearly satisfy constraints → SFT messages."""
    out = []
    for comp in row["completions"]:
        if float(comp.get("pass_rate", 0.0)) < min_pass_rate and not comp.get("all_pass"):
            continue
        out.append(
            {
                "messages": [
                    {"role": "system", "content": row.get("system_prompt", SYSTEM_PROMPT)},
                    {"role": "user", "content": row["instruction"]},
                    {"role": "assistant", "content": comp["text"]},
                ],
                "id": row["id"],
            }
        )
    # If none pass, take highest reward completion once
    if not out and row["completions"]:
        best = max(row["completions"], key=lambda c: float(c.get("reward", c.get("pass_rate", 0.0))))
        out.append(
            {
                "messages": [
                    {"role": "system", "content": row.get("system_prompt", SYSTEM_PROMPT)},
                    {"role": "user", "content": row["instruction"]},
                    {"role": "assistant", "content": best["text"]},
                ],
                "id": row["id"],
            }
        )
    return out


def export_from_scored(
    scored_path: Path,
    export_dir: Path,
    *,
    split: str,
) -> dict[str, int]:
    rows = read_jsonl(scored_path)
    export_dir.mkdir(parents=True, exist_ok=True)
    off_path = export_dir / f"offline_grpo_{split}.jsonl"
    sft_path = export_dir / f"sft_{split}.jsonl"
    n_off = n_sft = 0
    with off_path.open("w", encoding="utf-8") as fo, sft_path.open("w", encoding="utf-8") as fs:
        for row in rows:
            fo.write(json.dumps(to_offline_grpo_row(row), ensure_ascii=False) + "\n")
            n_off += 1
            for sft in to_sft_rows(row):
                fs.write(json.dumps(sft, ensure_ascii=False) + "\n")
                n_sft += 1
    return {"offline_grpo": n_off, "sft": n_sft, "offline_path": str(off_path), "sft_path": str(sft_path)}
