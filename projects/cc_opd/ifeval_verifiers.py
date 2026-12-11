"""Pure-Python verifiers for google/IFEval instruction ids (stdlib only).

A compact re-implementation of the checks in google-research/IFEval's instructions.py, covering
every instruction id that appears in google/IFEval. No third-party packages and no HF token, so
the judges' rerun can score IFEval offline. ``language:response_language`` has no stdlib check;
it uses a Unicode-script heuristic and returns ``None`` (unsupported) when the language is not in
the small built-in map.

Every ``verify_instruction_*`` returns ``bool``; ``verify_instruction`` dispatches on the id and
returns ``None`` for unknown/unsupported ids so callers can score them as neutral.
"""

from __future__ import annotations

import json
import re
import string
import unicodedata
from collections.abc import Sequence

_WORD_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)
_BULLET_RE = re.compile(r"^\s*[*\-]\s+\S", flags=re.MULTILINE)
_HIGHLIGHT_RE = re.compile(r"\*\*?[^*\n]+\*\*?")
_PLACEHOLDER_RE = re.compile(r"\[[^\]\n]+\]")
_TITLE_RE = re.compile(r"<<.+?>>", flags=re.DOTALL)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _count_keyword(text: str, keyword: str) -> int:
    return len(re.findall(rf"\b{re.escape(keyword)}\b", text, flags=re.IGNORECASE))


def _relation_ok(count: int, relation: str, target: int) -> bool:
    if relation == "at least":
        return count >= target
    if relation == "less than":
        return count < target
    raise ValueError(f"Unsupported relation: {relation!r}")


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


def _paragraphs(text: str) -> list[str]:
    return [p for p in text.split("\n\n") if p.strip()]


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"[.!?]+", text) if s.strip()]


# --- language:response_language (heuristic, stdlib only) ---

_LANG_SCRIPTS = {
    "zh": ("HAN", "CJK"),  # Han characters are named "CJK UNIFIED IDEOGRAPH-..."
    "ja": ("HIRAGANA", "KATAKANA", "CJK"),
    "ko": ("HANGUL",),
    "ar": ("ARABIC",),
    "ru": ("CYRILLIC",),
    "uk": ("CYRILLIC",),
    "bg": ("CYRILLIC",),
    "hi": ("DEVANAGARI",),
    "bn": ("BENGALI",),
    "ta": ("TAMIL",),
    "te": ("TELUGU",),
    "th": ("THAI",),
    "el": ("GREEK",),
    "he": ("HEBREW",),
}


def _check_language(response: str, language: str) -> bool | None:
    language = (language or "").lower()
    letters = [c for c in response if c.isalpha()]
    if not letters:
        return False
    if language in ("en", "english"):
        latin = sum(1 for c in letters if ord(c) < 128)
        return latin / len(letters) >= 0.95
    scripts = _LANG_SCRIPTS.get(language.split("-")[0])
    if scripts is None:
        return None
    hits = 0
    for ch in letters:
        try:
            name = unicodedata.name(ch).upper()
        except ValueError:
            continue
        if any(script in name for script in scripts):
            hits += 1
    return hits / len(letters) >= 0.5


def verify_instruction(response: str, instruction_id: str, kwargs: dict | None = None) -> bool | None:
    """Return whether ``response`` satisfies one instruction, or ``None`` if unsupported.

    ``None`` covers unknown instruction ids (IF_multi_constraints_upto5 carries more id types
    than google/IFEval) and missing/misaligned kwargs, so callers score those as neutral.
    """
    try:
        return _dispatch(response, instruction_id, kwargs or {})
    except (KeyError, TypeError, ValueError):
        return None


def _dispatch(response: str, instruction_id: str, kwargs: dict) -> bool | None:
    family, _, name = instruction_id.partition(":")

    if instruction_id == "punctuation:no_comma":
        return "," not in response

    if instruction_id == "keywords:existence":
        keywords = kwargs.get("keywords") or [kwargs["keyword"]]
        return all(re.search(str(k), response, flags=re.IGNORECASE) for k in keywords)
    if instruction_id == "keywords:frequency":
        count = _count_keyword(response, str(kwargs["keyword"]))
        return _relation_ok(count, str(kwargs.get("relation", "at least")), int(kwargs["frequency"]))
    if instruction_id == "keywords:forbidden_words":
        return all(_count_keyword(response, str(w)) == 0 for w in kwargs["forbidden_words"])
    if instruction_id == "keywords:letter_frequency":
        letter = str(kwargs["letter"]).lower()
        count = sum(1 for ch in response.lower() if ch == letter)
        relation = str(kwargs.get("let_relation") or kwargs.get("relation") or "at least")
        frequency = kwargs.get("let_frequency", kwargs.get("let_count"))
        return _relation_ok(count, relation, int(frequency))
    if instruction_id == "keywords:word_once":
        return _count_keyword(response, str(kwargs["keyword"])) == 1
    if instruction_id == "last_word:last_word_answer":
        words = _words(response)
        return bool(words) and words[-1].lower().strip(string.punctuation) == str(kwargs["last_word"]).lower().strip(string.punctuation)

    if instruction_id == "language:response_language":
        return _check_language(response, str(kwargs.get("language", "")))

    if instruction_id == "length_constraints:number_sentences":
        return _relation_ok(len(_sentences(response)), str(kwargs.get("relation", "at least")), int(kwargs["num_sentences"]))
    if instruction_id in ("length_constraints:number_paragraphs", "paragraphs:paragraphs2"):
        return len(_paragraphs(response)) == int(kwargs["num_paragraphs"])
    if instruction_id == "length_constraints:number_words":
        return _relation_ok(len(response.split()), str(kwargs.get("relation", "at least")), int(kwargs["num_words"]))
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paragraphs = _paragraphs(response)
        nth = int(kwargs["nth_paragraph"])
        if kwargs.get("num_paragraphs") is not None and len(paragraphs) != int(kwargs["num_paragraphs"]):
            return False
        if nth < 1 or nth > len(paragraphs):
            return False
        return paragraphs[nth - 1].strip().lower().startswith(str(kwargs["first_word"]).lower())

    if instruction_id == "detectable_content:number_placeholders":
        return len(_PLACEHOLDER_RE.findall(response)) >= int(kwargs["num_placeholders"])
    if instruction_id == "detectable_content:postscript":
        return str(kwargs.get("postscript_marker", "Postscript:")) in response

    if instruction_id == "detectable_format:number_bullet_lists":
        return len(_BULLET_RE.findall(response)) == int(kwargs["num_bullets"])
    if instruction_id == "detectable_format:constrained_response":
        options = kwargs.get("constrained_options") or [
            "My answer is yes.",
            "My answer is no.",
            "My answer is maybe.",
        ]
        return response.strip().lower() in {str(o).strip().lower() for o in options}
    if instruction_id == "detectable_format:number_highlighted_sections":
        return len(_HIGHLIGHT_RE.findall(response)) >= int(kwargs["num_highlights"])
    if instruction_id == "detectable_format:multiple_sections":
        spliter = str(kwargs.get("section_spliter", "Section"))
        parts = response.split(spliter)
        sections = [p for p in parts[1:]] if len(parts) > 1 else []
        return len(parts) - 1 == int(kwargs["num_sections"]) and all(p.strip() for p in sections)
    if instruction_id == "detectable_format:json_format":
        try:
            json.loads(_strip_fences(response))
            return True
        except (json.JSONDecodeError, TypeError):
            return False
    if instruction_id == "detectable_format:title":
        return _TITLE_RE.search(response) is not None

    if instruction_id == "combination:two_responses":
        parts = response.split("******")
        return len(parts) == 2 and all(p.strip() for p in parts)
    if instruction_id == "combination:repeat_prompt":
        prompt = str(kwargs.get("prompt_to_repeat", ""))
        return bool(prompt) and response.strip().startswith(prompt.strip())

    if instruction_id == "startend:quotation":
        stripped = response.strip()
        return len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"')
    if instruction_id == "startend:end_checker":
        return response.strip().lower().endswith(str(kwargs["end_phrase"]).lower())

    if instruction_id == "change_case:english_capital":
        return re.search(r"[a-z]", response) is None
    if instruction_id == "change_case:english_lowercase":
        return re.search(r"[A-Z]", response) is None
    if instruction_id == "change_case:capital_word_frequency":
        capitals = [w for w in _words(response) if w.isupper() and any(c.isalpha() for c in w)]
        return _relation_ok(len(capitals), str(kwargs.get("capital_relation", "at least")), int(kwargs["capital_frequency"]))

    return None


def verify_instruction_list(
    response: str,
    instruction_ids: Sequence[str],
    kwargs_list: Sequence[dict] | None = None,
) -> tuple[bool, float, dict[str, bool | None]]:
    """Verify every instruction of one IFEval prompt.

    Returns ``(all_satisfied, fraction_satisfied, per_instruction)``. Unsupported instructions
    (``None``) count as satisfied-neutral in the fraction and are reported in the details dict.
    """
    kwargs_list = list(kwargs_list or [{}] * len(instruction_ids))
    details: dict[str, bool | None] = {}
    for i, instruction_id in enumerate(instruction_ids):
        kw = kwargs_list[i] if i < len(kwargs_list) else {}
        details[instruction_id] = verify_instruction(response, instruction_id, kw)
    scored = [v for v in details.values() if v is not None]
    all_ok = all(v is not False for v in details.values())
    frac = (sum(1 for v in scored if v) / len(scored)) if scored else 1.0
    return all_ok, frac, details
