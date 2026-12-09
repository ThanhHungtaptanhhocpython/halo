"""Student rollouts: mock or Hugging Face generate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constraints import Constraint, all_pass, pass_rate
from .prompts import SYSTEM_PROMPT, inst


def _constraints(row: dict[str, Any]) -> list[Constraint]:
    return [Constraint(**c) for c in row["constraints"]]


def mock_completion(row: dict[str, Any], k: int) -> str:
    """Heuristic completion that often satisfies some constraints (for CI)."""
    cons = _constraints(row)
    parts: list[str] = []
    start = next((c for c in cons if c.type == "start_phrase"), None)
    if start:
        parts.append(str(start.args["phrase"]))
    title = next((c for c in cons if c.type == "uppercase_title_line"), None)
    if title:
        parts.append("PRACTICAL OVERVIEW")
    bullets = next((c for c in cons if c.type == "bullet_count"), None)
    numbered = next((c for c in cons if c.type == "numbered_list"), None)
    include = next((c for c in cons if c.type == "include_keyword"), None)
    body_bits = [
        "Focus on consistency and recovery.",
        "Track progress weekly.",
        "Keep the plan simple.",
        "Review results and adjust.",
        "Share updates with your team.",
    ]
    if bullets:
        n = int(bullets.args["n"])
        for i in range(n):
            line = f"- {body_bits[i % len(body_bits)]}"
            if include and i == 0:
                line += f" {include.args['keyword']}"
            parts.append(line)
    elif numbered:
        n = int(numbered.args["n"])
        for i in range(n):
            line = f"{i+1}. {body_bits[i % len(body_bits)]}"
            if include and i == 0:
                line += f" {include.args['keyword']}"
            parts.append(line)
    elif next((c for c in cons if c.type == "json_only"), None):
        obj = {"summary": "brief", "items": body_bits[:3]}
        if include:
            obj["keyword"] = include.args["keyword"]
        parts = [json.dumps(obj)]
    else:
        text = " ".join(body_bits[:3])
        if include:
            text += f" {include.args['keyword']}"
        parts.append(text)

    # k indexes a deliberately worse variant
    if k % 3 == 2:
        parts = ["I refuse to follow formatting rules."]
    elif k % 3 == 1 and not next((c for c in cons if c.type == "json_only"), None):
        parts.append("extra fluff " * 5)

    post = next((c for c in cons if c.type == "postscript"), None)
    if post and k % 3 != 2:
        parts.append("P.S. Remember to verify constraints.")
    end = next((c for c in cons if c.type == "end_phrase"), None)
    if end and k % 3 != 2:
        parts.append(str(end.args["phrase"]))

    text = "\n".join(parts)
    if next((c for c in cons if c.type == "all_lowercase"), None) and k % 3 != 2:
        text = text.lower()
    if next((c for c in cons if c.type == "wrap_double_quotes"), None) and k % 3 != 2:
        text = f'"{text}"'
    return text


def generate_mock_rollouts(rows: list[dict[str, Any]], *, n_completions: int = 4) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        cons = _constraints(row)
        completions = []
        for k in range(n_completions):
            y = mock_completion(row, k)
            completions.append(
                {
                    "text": y,
                    "pass_rate": pass_rate(y, cons),
                    "all_pass": all_pass(y, cons),
                    "backend": "mock",
                }
            )
        out.append(
            {
                "id": row["id"],
                "split": row["split"],
                "query": row["query"],
                "constraints": row["constraints"],
                "instruction": row["instruction"],
                "system_prompt": row.get("system_prompt", SYSTEM_PROMPT),
                "completions": completions,
            }
        )
    return out


def generate_hf_rollouts(
    rows: list[dict[str, Any]],
    *,
    model_name: str,
    n_completions: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    device: str | None = None,
) -> list[dict[str, Any]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise SystemExit("Install torch extras: pip install -e '.[torch]'") from e

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", trust_remote_code=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    out: list[dict[str, Any]] = []
    for row in rows:
        cons = _constraints(row)
        messages = [
            {"role": "system", "content": row.get("system_prompt", SYSTEM_PROMPT)},
            {"role": "user", "content": inst(row["query"], cons)},
        ]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)
        completions = []
        for k in range(n_completions):
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    pad_token_id=tok.eos_token_id,
                )
            new_tokens = gen[0][inputs["input_ids"].shape[-1] :]
            text = tok.decode(new_tokens, skip_special_tokens=True)
            completions.append(
                {
                    "text": text,
                    "pass_rate": pass_rate(text, cons),
                    "all_pass": all_pass(text, cons),
                    "backend": "hf",
                    "model": model_name,
                    "sample_index": k,
                }
            )
        out.append(
            {
                "id": row["id"],
                "split": row["split"],
                "query": row["query"],
                "constraints": row["constraints"],
                "instruction": row["instruction"],
                "system_prompt": row.get("system_prompt", SYSTEM_PROMPT),
                "completions": completions,
            }
        )
    return out


def write_rollouts(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
