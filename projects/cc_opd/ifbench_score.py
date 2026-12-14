"""Score IFBench with the official AllenAI verifiers (vendored under ``vendor/``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE / "vendor"

DEFAULT_IFEVAL_TEST = _HERE / "data" / "IFBench_test.jsonl"


def load_ifbench_items(path: Path | None = None) -> list[dict[str, Any]]:
    src = path or DEFAULT_IFEVAL_TEST
    items = []
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
    return items


def score_ifbench_responses(
    items: list[dict[str, Any]],
    responses: list[str],
    *,
    loose: bool = False,
) -> dict[str, Any]:
    """Map prompts → responses and run strict (default) or loose IFBench scoring."""
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    import ifbench_evaluation_lib as evaluation_lib  # noqa: PLC0415

    if len(items) != len(responses):
        raise ValueError(f"items ({len(items)}) and responses ({len(responses)}) length mismatch")
    prompt_to_response = {it["prompt"]: resp for it, resp in zip(items, responses)}
    inputs = [
        evaluation_lib.InputExample(
            key=it["key"],
            instruction_id_list=list(it["instruction_id_list"]),
            prompt=it["prompt"],
            kwargs=list(it["kwargs"]),
        )
        for it in items
    ]
    scorer = (
        evaluation_lib.test_instruction_following_loose
        if loose
        else evaluation_lib.test_instruction_following_strict
    )
    outputs = [scorer(inp, prompt_to_response) for inp in inputs]
    strict_hits = sum(int(o.follow_all_instructions) for o in outputs)
    n = max(len(outputs), 1)
    inst_hits = 0
    inst_total = 0
    for o in outputs:
        for ok in o.follow_instruction_list:
            inst_total += 1
            inst_hits += int(bool(ok))
    return {
        "num_prompts": len(outputs),
        "prompt_strict_accuracy": round(strict_hits / n * 100.0, 2),
        "instruction_accuracy": round(inst_hits / max(inst_total, 1) * 100.0, 2),
        "mode": "loose" if loose else "strict",
        "samples": [
            {
                "key": inp.key,
                "prompt": out.prompt,
                "response": out.response,
                "strict_pass": out.follow_all_instructions,
                "follow_instruction_list": out.follow_instruction_list,
            }
            for inp, out in zip(inputs, outputs)
        ],
    }
