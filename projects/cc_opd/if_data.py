"""Loaders and parsers for ``allenai/IF_multi_constraints_upto5`` and ``google/IFEval``.

Stdlib-only core: parsing, constraint splitting, leave-one-out text edits and the IFEval
overlap filter need nothing beyond the standard library, so the CPU tests and the judges'
tokenless rerun work without ``datasets``/``pyarrow``. Reading a parquet/HF source lazily
imports ``datasets`` (present in the Halo image via pyproject.toml) only when the source is
not a local ``.jsonl`` file.

Schema of ``allenai/IF_multi_constraints_upto5`` (verified against the live dataset):
``key`` (str), ``messages`` (single user message; the constraints are appended verbatim),
``ground_truth`` (Python-literal string ``[{"instruction_id": [...], "kwargs": [...]}]``),
``dataset`` ("ifeval" for every row), ``constraint_type`` ("multi"), ``constraint``
(constraint texts joined by ``"\\t"``).

Schema of ``google/IFEval``: jsonl rows ``{"key", "prompt", "instruction_id_list", "kwargs"}``.
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any

from constraints import ConstraintSpec, MultiConstraintExample


def normalize_text(text: str) -> str:
    """Lowercase, keep alphanumerics only, collapse whitespace — for exact-overlap filtering."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_ground_truth(ground_truth: str | list) -> list[dict[str, Any]]:
    """Parse the ``ground_truth`` literal of an IF_multi_constraints row."""
    if isinstance(ground_truth, str):
        parsed = ast.literal_eval(ground_truth)
    else:
        parsed = ground_truth
    if not isinstance(parsed, list) or not parsed:
        return []
    entry = parsed[0]
    return [{"instruction_id": list(entry.get("instruction_id", [])), "kwargs": list(entry.get("kwargs", []))}]


def parse_if_multi_row(row: dict[str, Any]) -> dict[str, Any]:
    """Parse one raw IF_multi_constraints row into plain dicts.

    Returns ``key``, ``instruction`` (the full user message, constraints included),
    ``base_prompt`` (user message with every constraint text removed once),
    ``constraints`` (tab-split list) and the aligned ``instruction_ids``/``kwargs``.
    """
    messages = row["messages"]
    user_message = next(m["content"] for m in messages if m.get("role") == "user")
    constraints = [c for c in str(row.get("constraint", "")).split("\t") if c.strip()]
    gt = parse_ground_truth(row.get("ground_truth", "[]"))
    instruction_ids: list[str] = gt[0]["instruction_id"] if gt else []
    kwargs_list: list[dict] = gt[0]["kwargs"] if gt else []

    base_prompt = user_message
    for clause in constraints:
        base_prompt = base_prompt.replace(clause, " ", 1)

    return {
        "key": row.get("key"),
        "instruction": user_message,
        "base_prompt": base_prompt.strip(),
        "constraints": constraints,
        "instruction_ids": instruction_ids,
        "kwargs": kwargs_list,
    }


def parsed_to_example(parsed: dict[str, Any], idx: int) -> MultiConstraintExample:
    """Turn a parsed row into a MultiConstraintExample whose LOO prompts edit the raw text.

    Each constraint becomes a ``ConstraintSpec(kind="ifeval")`` carrying its aligned
    instruction id/kwargs (when the ground truth aligns 1:1 with the tab-split constraints)
    so the pure-Python verifiers can score it; ``instruction`` holds the verbatim user
    message so LOO prompts remove exactly one constraint substring.
    """
    constraints = parsed["constraints"]
    ids = parsed["instruction_ids"]
    kws = parsed["kwargs"]
    aligned = len(ids) == len(constraints) and len(ids) > 0
    specs = []
    for i, clause in enumerate(constraints):
        if aligned:
            value = {"instruction_id": ids[i], "kwargs": kws[i] if i < len(kws) else {}}
        else:
            value = {"instruction_id": None, "kwargs": {}}
        specs.append(ConstraintSpec(kind="ifeval", value=value, clause=clause))
    return MultiConstraintExample(
        id=f"if_{idx:05d}",
        query=parsed["instruction"],
        constraints=tuple(specs),
        instruction=parsed["instruction"],
    )


def load_raw_if_multi_rows(source: str) -> list[dict[str, Any]]:
    """Load raw IF_multi_constraints rows from a local .jsonl file or a HF dataset id/path.

    Local ``.jsonl`` (one raw row per line) is read with stdlib only; anything else goes
    through ``datasets.load_dataset`` (available in the Halo image, no token needed for
    this public dataset).
    """
    path = Path(source)
    if path.suffix == ".jsonl" and path.exists():
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    from datasets import load_dataset  # lazy: only needed for parquet/HF sources

    ds = load_dataset(source)
    split = ds[list(ds.keys())[0]]
    return [dict(row) for row in split]


def load_ifeval_items(source: str) -> list[dict[str, Any]]:
    """Load google/IFEval items: ``{"key", "prompt", "instruction_id_list", "kwargs"}``.

    Accepts a local ``.jsonl`` (one item per line), the ``.json`` export from
    ``export_ifeval_json`` (``{"items": [...]}``), or a HF dataset id.
    """
    path = Path(source)
    if path.suffix == ".jsonl" and path.exists():
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if path.suffix == ".json" and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items", payload if isinstance(payload, list) else [])
        return [
            {
                "key": item.get("key"),
                "prompt": item["prompt"],
                "instruction_id_list": list(item.get("instruction_id_list", [])),
                "kwargs": list(item.get("kwargs", [])),
            }
            for item in items
        ]
    from datasets import load_dataset  # lazy

    ds = load_dataset(source)
    split = ds[list(ds.keys())[0]]
    items = []
    for row in split:
        items.append(
            {
                "key": row.get("key"),
                "prompt": row["prompt"],
                "instruction_id_list": list(row.get("instruction_id_list", [])),
                "kwargs": list(row.get("kwargs", [])),
            }
        )
    return items


def ifeval_filter_set(items: list[dict[str, Any]]) -> set[str]:
    """Normalized prompt texts of IFEval, used to drop any overlapping training prompt."""
    return {normalize_text(item["prompt"]) for item in items if item.get("prompt")}


def select_if_examples(
    raw_rows: list[dict[str, Any]],
    num: int,
    seed: int,
    *,
    min_constraints: int = 2,
    max_constraints: int = 5,
    ifeval_norm: set[str] | None = None,
) -> tuple[list[MultiConstraintExample], dict[str, int]]:
    """Parse, filter and sample IF_multi_constraints rows into training examples.

    Drops rows outside ``[min_constraints, max_constraints]`` constraints, any row whose full
    instruction OR base prompt normalizes to a google/IFEval prompt (100% overlap removal),
    and duplicate instructions. Returns the sampled examples plus filter statistics.
    """
    stats = {
        "total_rows": len(raw_rows),
        "dropped_constraint_count": 0,
        "dropped_ifeval_overlap": 0,
        "dropped_duplicate": 0,
        "kept": 0,
    }
    rng = random.Random(seed)
    seen: set[str] = set()
    examples: list[MultiConstraintExample] = []
    for idx, row in enumerate(raw_rows):
        parsed = parse_if_multi_row(row)
        n = len(parsed["constraints"])
        if not (min_constraints <= n <= max_constraints):
            stats["dropped_constraint_count"] += 1
            continue
        if ifeval_norm is not None:
            if normalize_text(parsed["instruction"]) in ifeval_norm or normalize_text(parsed["base_prompt"]) in ifeval_norm:
                stats["dropped_ifeval_overlap"] += 1
                continue
        norm = normalize_text(parsed["instruction"])
        if norm in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(norm)
        examples.append(parsed_to_example(parsed, idx))
    rng.shuffle(examples)
    sampled = examples[:num]
    stats["kept"] = len(sampled)
    return sampled, stats


def export_ifeval_json(items: list[dict[str, Any]], path: Path, *, model: str = "") -> None:
    """Write IFEval items to a local json file so eval never needs a HF token at rerun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "source": "google/IFEval", "items": items}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
