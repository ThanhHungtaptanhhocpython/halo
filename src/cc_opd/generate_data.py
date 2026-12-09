"""Synthetic multi-constraint IF dataset generator."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .constraints import Constraint, make_constraint
from .prompts import SYSTEM_PROMPT, inst

QUERIES = [
    "Explain three benefits of regular exercise.",
    "Summarize how photosynthesis works for a middle-school student.",
    "List practical tips for improving sleep quality.",
    "Describe the water cycle in simple terms.",
    "Give advice for preparing for a technical interview.",
    "Explain what inflation is and why it matters.",
    "Outline steps to start a small vegetable garden.",
    "Compare renewable and non-renewable energy sources briefly.",
    "Describe good habits for managing personal finances.",
    "Explain how the internet routes a web request at a high level.",
    "Suggest ways to reduce plastic waste at home.",
    "Describe the difference between weather and climate.",
    "Explain basic first aid for a minor burn.",
    "Give a short overview of how vaccines work.",
    "List ways teams can communicate more effectively remotely.",
]

KEYWORD_POOL = [
    "Hardware Components",
    "Software Components",
    "barriers",
    "photosynthesis",
    "budget",
    "resilience",
    "throughput",
    "checklist",
]

EXCLUDE_POOL = ["literally", "obviously", "basically", "definitely", "amazing"]

START_PHRASES = ["Answer:", "Summary:", "Here is the response:", "KEY POINTS:"]
END_PHRASES = ["[END]", "(done)", "— fin."]


def _cid(seed: int, i: int) -> str:
    return f"c{seed % 100000}_{i}"


def sample_constraints(r: random.Random, seed: int, n: int) -> list[Constraint]:
    """Sample n compatible constraints (avoid obvious conflicts)."""
    types = [
        "include_keyword",
        "exclude_keyword",
        "bullet_count",
        "numbered_list",
        "start_phrase",
        "end_phrase",
        "max_words",
        "min_words",
        "json_only",
        "all_lowercase",
        "wrap_double_quotes",
        "postscript",
        "uppercase_title_line",
    ]
    # Incompatible pairs: don't mix json_only with list formats / wrap quotes / lowercase title etc.
    chosen_types: list[str] = []
    pool = types[:]
    r.shuffle(pool)
    for t in pool:
        if len(chosen_types) >= n:
            break
        if t == "json_only" and any(
            x in chosen_types
            for x in (
                "bullet_count",
                "numbered_list",
                "wrap_double_quotes",
                "all_lowercase",
                "postscript",
                "uppercase_title_line",
                "start_phrase",
            )
        ):
            continue
        if t in {"bullet_count", "numbered_list"} and "json_only" in chosen_types:
            continue
        if t == "wrap_double_quotes" and ("json_only" in chosen_types or "bullet_count" in chosen_types):
            continue
        if t == "all_lowercase" and "uppercase_title_line" in chosen_types:
            continue
        if t == "uppercase_title_line" and "all_lowercase" in chosen_types:
            continue
        if t == "max_words" and "min_words" in chosen_types:
            continue
        if t == "min_words" and "max_words" in chosen_types:
            continue
        if t == "bullet_count" and "numbered_list" in chosen_types:
            continue
        if t == "numbered_list" and "bullet_count" in chosen_types:
            continue
        chosen_types.append(t)

    while len(chosen_types) < n:
        # fill with safe include/exclude
        chosen_types.append(r.choice(["include_keyword", "exclude_keyword", "postscript", "end_phrase"]))

    constraints: list[Constraint] = []
    for i, t in enumerate(chosen_types[:n]):
        cid = _cid(seed, i)
        if t == "include_keyword":
            constraints.append(make_constraint(t, cid, keyword=r.choice(KEYWORD_POOL)))
        elif t == "exclude_keyword":
            constraints.append(make_constraint(t, cid, keyword=r.choice(EXCLUDE_POOL)))
        elif t == "bullet_count":
            constraints.append(make_constraint(t, cid, n=r.choice([3, 4, 5])))
        elif t == "numbered_list":
            constraints.append(make_constraint(t, cid, n=r.choice([3, 4])))
        elif t == "start_phrase":
            constraints.append(make_constraint(t, cid, phrase=r.choice(START_PHRASES)))
        elif t == "end_phrase":
            constraints.append(make_constraint(t, cid, phrase=r.choice(END_PHRASES)))
        elif t == "max_words":
            constraints.append(make_constraint(t, cid, n=r.choice([40, 60, 80])))
        elif t == "min_words":
            constraints.append(make_constraint(t, cid, n=r.choice([25, 35, 50])))
        elif t == "json_only":
            constraints.append(make_constraint(t, cid))
        elif t == "all_lowercase":
            constraints.append(make_constraint(t, cid))
        elif t == "wrap_double_quotes":
            constraints.append(make_constraint(t, cid))
        elif t == "postscript":
            constraints.append(make_constraint(t, cid))
        elif t == "uppercase_title_line":
            constraints.append(make_constraint(t, cid))
        else:
            raise KeyError(t)
    return constraints


def make_sample(seed: int, split: str) -> dict[str, Any]:
    r = random.Random(seed)
    q = r.choice(QUERIES)
    n = r.randint(2, 6)
    constraints = sample_constraints(r, seed, n)
    instruction = inst(q, constraints)
    prompt_hash = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
    return {
        "id": f"{split}-{seed}",
        "split": split,
        "seed": seed,
        "query": q,
        "constraints": [c.to_dict() for c in constraints],
        "n_constraints": len(constraints),
        "instruction": instruction,
        "system_prompt": SYSTEM_PROMPT,
        "prompt_hash": prompt_hash,
    }


def constraints_from_dicts(rows: list[dict[str, Any]]) -> list[Constraint]:
    return [Constraint(**row) for row in rows]


def generate_split(out_dir: Path, *, split: str, start_seed: int, count: int) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{split}.jsonl"
    rows: list[dict[str, Any]] = []
    with path.open("w", encoding="utf-8") as f:
        for i in range(count):
            seed = start_seed + i
            row = make_sample(seed, split)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def assert_disjoint(*row_lists: list[dict[str, Any]]) -> None:
    hashes: set[str] = set()
    ids: set[str] = set()
    for rows in row_lists:
        for row in rows:
            if row["prompt_hash"] in hashes:
                raise RuntimeError(f"prompt_hash collision: {row['id']}")
            if row["id"] in ids:
                raise RuntimeError(f"id collision: {row['id']}")
            hashes.add(row["prompt_hash"])
            ids.add(row["id"])


def generate_all(
    out_dir: Path,
    *,
    train: int = 2000,
    eval_n: int = 200,
    smoke: int = 50,
    train_start: int = 1_000_000,
    eval_start: int = 2_000_000,
    smoke_start: int = 3_000_000,
) -> dict[str, int]:
    train_rows = generate_split(out_dir, split="train", start_seed=train_start, count=train)
    eval_rows = generate_split(out_dir, split="eval", start_seed=eval_start, count=eval_n)
    smoke_rows = generate_split(out_dir, split="smoke", start_seed=smoke_start, count=smoke)
    assert_disjoint(train_rows, eval_rows, smoke_rows)
    summary = {"train": len(train_rows), "eval": len(eval_rows), "smoke": len(smoke_rows), "out": str(out_dir)}
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
