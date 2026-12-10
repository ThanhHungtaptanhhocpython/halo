"""Multi-constraint instruction representation, leave-one-out counterfactual prompts, and programmatic verifiers."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ConstraintSpec:
    kind: str  # "max_words" | "min_words" | "include_keyword" | "forbid_word" | "bullet_count" | "json_format"
    value: str | int
    clause: str


@dataclass(frozen=True)
class MultiConstraintExample:
    id: str
    query: str
    constraints: tuple[ConstraintSpec, ...]
    # When set (e.g. rows from allenai/IF_multi_constraints_upto5), this is the verbatim full
    # instruction text and LOO prompts are built by removing one clause substring from it.
    instruction: str | None = None

    def to_dict(self) -> dict:
        out = {
            "id": self.id,
            "query": self.query,
            "constraints": [asdict(c) for c in self.constraints],
        }
        if self.instruction is not None:
            out["instruction"] = self.instruction
        return out


def build_instruction(query: str, constraints: tuple[ConstraintSpec, ...] | list[ConstraintSpec]) -> str:
    """Format query and active constraints into a single natural-language instruction ``inst(q, C)``."""
    if not constraints:
        return query.strip()
    clauses = "\n".join(f"- {c.clause}" for c in constraints)
    return f"{query.strip()}\n\nRequirements:\n{clauses}"


def build_loo_prompts(
    query: str,
    constraints: tuple[ConstraintSpec, ...] | list[ConstraintSpec],
) -> tuple[str, list[str]]:
    """Return ``(full_prompt, [loo_prompt_0, ..., loo_prompt_{N-1}])`` where ``loo_prompt_i`` omits ``c_i``."""
    full_prompt = build_instruction(query, constraints)
    loo_prompts = [
        build_instruction(query, [c for j, c in enumerate(constraints) if j != i])
        for i in range(len(constraints))
    ]
    return full_prompt, loo_prompts


def example_loo_prompts(example: MultiConstraintExample) -> tuple[str, list[str]]:
    """``(full_prompt, [loo_i])`` for an example, editing the verbatim instruction when present.

    For synthetic examples the full instruction is rebuilt from query + clauses; for real-data
    examples (``instruction`` set) the full text is used as-is and ``loo_i`` removes exactly the
    i-th clause substring once, so the remaining constraints stay verbatim.
    """
    if example.instruction is not None:
        full = example.instruction
        loos = []
        for i, clause in enumerate(example.constraints):
            if clause.clause in full:
                loos.append(full.replace(clause.clause, "", 1))
            else:
                others = [c for j, c in enumerate(example.constraints) if j != i]
                loos.append(build_instruction(example.query, others))
        return full, loos
    return build_loo_prompts(example.query, example.constraints)


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


def verify_constraint(response: str, spec: ConstraintSpec) -> bool:
    """Verify a single programmatic constraint against ``response``."""
    if spec.kind == "max_words":
        return _word_count(response) <= int(spec.value)
    if spec.kind == "min_words":
        return _word_count(response) >= int(spec.value)
    if spec.kind == "include_keyword":
        return str(spec.value).lower() in response.lower()
    if spec.kind == "forbid_word":
        pattern = rf"\b{re.escape(str(spec.value))}\b"
        return re.search(pattern, response, flags=re.IGNORECASE) is None
    if spec.kind == "bullet_count":
        bullets = [ln for ln in response.splitlines() if re.match(r"^\s*[-*]\s+\S+", ln)]
        return len(bullets) == int(spec.value)
    if spec.kind == "json_format":
        try:
            parsed = json.loads(_strip_json_fences(response))
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(parsed, dict)
    if spec.kind == "ifeval":
        # Real-data constraint from allenai/IF_multi_constraints_upto5: score it with the
        # pure-Python IFEval verifier. value = {"instruction_id": str|None, "kwargs": dict}.
        from ifeval_verifiers import verify_instruction  # lazy: same directory, stdlib only

        payload = spec.value
        if not isinstance(payload, dict):
            raise ValueError(f"ifeval constraint value must be a dict, got {type(payload)!r}")
        instruction_id = payload.get("instruction_id")
        if instruction_id is None:
            return True  # no aligned ground truth: neutral, never penalizes the reward
        result = verify_instruction(response, str(instruction_id), payload.get("kwargs") or {})
        return True if result is None else result
    raise ValueError(f"Unsupported constraint kind: {spec.kind!r}")


def verify_all_constraints(
    response: str,
    constraints: tuple[ConstraintSpec, ...] | list[ConstraintSpec],
) -> tuple[bool, float]:
    """Return ``(all_satisfied, fraction_satisfied)`` for instruction-level and constraint-level scoring."""
    if not constraints:
        return True, 1.0
    hits = [verify_constraint(response, c) for c in constraints]
    return all(hits), sum(hits) / len(hits)


_BASE_QUERIES = (
    "Explain why the sky appears blue during the day.",
    "Summarize three practical ways to reduce household electricity consumption.",
    "Describe the main differences between RAM and SSD storage.",
    "Give a brief overview of how vaccines train the immune system.",
    "Explain what causes ocean tides on Earth.",
    "Describe two benefits and one risk of remote work.",
    "Summarize how photosynthesis converts sunlight into chemical energy.",
    "Explain why indexing speeds up database queries.",
)

_KEYWORDS = ("energy", "light", "system", "data", "process", "efficiency", "balance", "speed")
_FORBIDDEN = ("actually", "basically", "simply", "obviously", "literally", "never", "always")


def generate_multi_constraint_dataset(
    num_samples: int,
    seed: int,
    min_constraints: int = 2,
    max_constraints: int = 4,
) -> list[MultiConstraintExample]:
    """Deterministically generate synthetic multi-constraint instruction examples."""
    rng = random.Random(seed)
    examples: list[MultiConstraintExample] = []

    for idx in range(num_samples):
        query = rng.choice(_BASE_QUERIES)
        k = rng.randint(min_constraints, max_constraints)

        use_json = rng.random() < 0.35
        pool: list[ConstraintSpec] = []

        max_w = rng.choice([45, 60, 80])
        min_w = rng.choice([15, 20, 25])
        pool.append(ConstraintSpec("max_words", max_w, f"Use at most {max_w} words."))
        pool.append(ConstraintSpec("min_words", min_w, f"Write at least {min_w} words."))

        kw = rng.choice(_KEYWORDS)
        pool.append(ConstraintSpec("include_keyword", kw, f"Include the word '{kw}' at least once."))

        fw = rng.choice(_FORBIDDEN)
        pool.append(ConstraintSpec("forbid_word", fw, f"Do not use the word '{fw}'."))

        if use_json:
            pool.append(ConstraintSpec("json_format", "dict", "Respond strictly as a valid JSON object."))
        else:
            nb = rng.choice([2, 3, 4])
            pool.append(ConstraintSpec("bullet_count", nb, f"Format the answer as exactly {nb} bullet points starting with '- '."))

        chosen = tuple(rng.sample(pool, min(k, len(pool))))
        examples.append(MultiConstraintExample(id=f"mc_{idx:05d}", query=query, constraints=chosen))

    return examples
