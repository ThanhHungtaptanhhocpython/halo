"""Verifiable multi-constraint catalog (IFEval-style)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Constraint:
    id: str
    type: str
    text: str
    args: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Verifier = Callable[[str, Constraint], bool]


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def verify_include_keyword(y: str, c: Constraint) -> bool:
    kw = str(c.args["keyword"])
    return kw.lower() in y.lower()


def verify_exclude_keyword(y: str, c: Constraint) -> bool:
    kw = str(c.args["keyword"])
    return kw.lower() not in y.lower()


def verify_bullet_count(y: str, c: Constraint) -> bool:
    n = int(c.args["n"])
    bullets = re.findall(r"(?m)^\s*[-*•]\s+\S", y)
    return len(bullets) == n


def verify_numbered_list(y: str, c: Constraint) -> bool:
    n = int(c.args["n"])
    nums = re.findall(r"(?m)^\s*\d+[.)]\s+\S", y)
    return len(nums) >= n


def verify_start_phrase(y: str, c: Constraint) -> bool:
    phrase = str(c.args["phrase"])
    return y.lstrip().startswith(phrase)


def verify_end_phrase(y: str, c: Constraint) -> bool:
    phrase = str(c.args["phrase"])
    return y.rstrip().endswith(phrase)


def verify_max_words(y: str, c: Constraint) -> bool:
    return len(_words(y)) <= int(c.args["n"])


def verify_min_words(y: str, c: Constraint) -> bool:
    return len(_words(y)) >= int(c.args["n"])


def verify_json_only(y: str, c: Constraint) -> bool:
    text = y.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL | re.I)
    if fence:
        text = fence.group(1)
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def verify_all_lowercase(y: str, c: Constraint) -> bool:
    letters = [ch for ch in y if ch.isalpha()]
    return bool(letters) and all(ch.islower() for ch in letters)


def verify_wrap_double_quotes(y: str, c: Constraint) -> bool:
    s = y.strip()
    return len(s) >= 2 and s.startswith('"') and s.endswith('"')


def verify_postscript(y: str, c: Constraint) -> bool:
    return bool(re.search(r"(?m)^\s*P\.S\.", y))


def verify_uppercase_title_line(y: str, c: Constraint) -> bool:
    first = y.strip().splitlines()[0] if y.strip() else ""
    letters = [ch for ch in first if ch.isalpha()]
    return bool(letters) and first == first.upper()


VERIFIERS: dict[str, Verifier] = {
    "include_keyword": verify_include_keyword,
    "exclude_keyword": verify_exclude_keyword,
    "bullet_count": verify_bullet_count,
    "numbered_list": verify_numbered_list,
    "start_phrase": verify_start_phrase,
    "end_phrase": verify_end_phrase,
    "max_words": verify_max_words,
    "min_words": verify_min_words,
    "json_only": verify_json_only,
    "all_lowercase": verify_all_lowercase,
    "wrap_double_quotes": verify_wrap_double_quotes,
    "postscript": verify_postscript,
    "uppercase_title_line": verify_uppercase_title_line,
}


def verify_one(y: str, c: Constraint) -> bool:
    fn = VERIFIERS.get(c.type)
    if fn is None:
        raise KeyError(f"unknown constraint type: {c.type}")
    return bool(fn(y, c))


def pass_rate(y: str, constraints: list[Constraint]) -> float:
    if not constraints:
        return 1.0
    return sum(1 for c in constraints if verify_one(y, c)) / len(constraints)


def all_pass(y: str, constraints: list[Constraint]) -> bool:
    return all(verify_one(y, c) for c in constraints)


def make_constraint(ctype: str, cid: str, **args: Any) -> Constraint:
    """Build a Constraint with canonical English text for the prompt."""
    if ctype == "include_keyword":
        text = f'Include the exact keyword "{args["keyword"]}" somewhere in your response.'
    elif ctype == "exclude_keyword":
        text = f'Do not use the word "{args["keyword"]}" anywhere in your response.'
    elif ctype == "bullet_count":
        text = f"Format the answer as exactly {args['n']} bullet points (each starting with '- ')."
    elif ctype == "numbered_list":
        text = f"Use a numbered list with at least {args['n']} items (1. 2. 3. ...)."
    elif ctype == "start_phrase":
        text = f'Start your response with the exact phrase: {args["phrase"]}'
    elif ctype == "end_phrase":
        text = f'End your response with the exact phrase: {args["phrase"]}'
    elif ctype == "max_words":
        text = f"Use at most {args['n']} words in the entire response."
    elif ctype == "min_words":
        text = f"Use at least {args['n']} words in the entire response."
    elif ctype == "json_only":
        text = "Reply with a single valid JSON object or array only (no prose outside JSON)."
    elif ctype == "all_lowercase":
        text = "Write the entire response in lowercase letters only."
    elif ctype == "wrap_double_quotes":
        text = 'Wrap the entire response in double quotes "like this".'
    elif ctype == "postscript":
        text = 'At the end of your response, add a postscript on its own line starting with "P.S.".'
    elif ctype == "uppercase_title_line":
        text = "Make the first line an ALL-CAPS title."
    else:
        raise KeyError(ctype)
    return Constraint(id=cid, type=ctype, text=text, args=dict(args))
