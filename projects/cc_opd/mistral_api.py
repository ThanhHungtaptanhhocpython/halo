"""Thin Mistral chat client for LLM-as-judge scoring (reads ``MISTRAL_API_KEY``)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any  # used by _message_text


# mistral-large-latest may return a thinking content list; medium/small return plain text.
DEFAULT_JUDGE_MODEL = "mistral-medium-latest"
DEFAULT_JUDGE_WORKERS = 16
API_URL = "https://api.mistral.ai/v1/chat/completions"


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
                elif isinstance(block.get("thinking"), list):
                    for t in block["thinking"]:
                        if isinstance(t, dict) and isinstance(t.get("text"), str):
                            parts.append(t["text"])
        return "\n".join(parts)
    return str(content)


def require_mistral_api_key() -> str:
    key = (os.environ.get("MISTRAL_API_KEY") or "").strip()
    if not key:
        raise SystemExit("MISTRAL_API_KEY is not set (put it in .env or pass as an HF Jobs secret)")
    return key


def mistral_chat(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    retries: int = 4,
) -> str:
    """Return the assistant text from one chat completion."""
    key = require_mistral_api_key()
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            API_URL,
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return _message_text(payload["choices"][0]["message"].get("content"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, IndexError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"mistral_chat failed after {retries} tries: {last_err!r}")


def judge_constraints(
    prompt: str,
    response: str,
    constraints: list[str],
    *,
    model: str = DEFAULT_JUDGE_MODEL,
) -> dict[str, Any]:
    """Ask the judge whether ``response`` satisfies every constraint; returns pass flags.

    Not the paper's GPT-4o / gpt-5.4-mini judge — same checklist idea, Mistral large as the grader.
    """
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(constraints))
    system = (
        "You are a strict instruction-following judge. "
        "For each numbered constraint, decide if the ASSISTANT response fully satisfies it. "
        'Reply with ONLY a JSON object: {"results":[{"id":1,"pass":true/false,"reason":"..."}, ...]} '
        "with one entry per constraint, same order."
    )
    user = (
        f"USER PROMPT:\n{prompt}\n\nASSISTANT RESPONSE:\n{response}\n\nCONSTRAINTS:\n{numbered}"
    )
    raw = mistral_chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        temperature=0.0,
        max_tokens=1200,
    )
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return {"all_pass": False, "per_constraint": [], "raw": raw, "parse_error": True}
    try:
        parsed = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return {"all_pass": False, "per_constraint": [], "raw": raw, "parse_error": True}
    rows = parsed.get("results") or []
    flags = [bool(r.get("pass")) for r in rows]
    while len(flags) < len(constraints):
        flags.append(False)
    flags = flags[: len(constraints)]
    return {
        "all_pass": bool(flags) and all(flags),
        "per_constraint": flags,
        "raw": raw,
        "parse_error": False,
    }


def judge_constraints_many(
    rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    workers: int = DEFAULT_JUDGE_WORKERS,
) -> list[dict[str, Any]]:
    """Judge many ``{prompt, response, constraints}`` rows concurrently; preserve order."""
    if not rows:
        return []
    n_workers = max(1, min(int(workers), len(rows)))
    out: list[dict[str, Any] | None] = [None] * len(rows)

    def _one(i: int, row: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return i, judge_constraints(
            row["prompt"], row["response"], list(row["constraints"]), model=model
        )

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_one, i, row) for i, row in enumerate(rows)]
        for fut in as_completed(futs):
            i, judged = fut.result()
            out[i] = judged
    return [r if r is not None else {"all_pass": False, "per_constraint": [], "parse_error": True} for r in out]
