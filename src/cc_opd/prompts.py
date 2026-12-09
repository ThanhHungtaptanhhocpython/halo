"""Build inst(q, C) and leave-one-out ablations by excising constraint spans."""

from __future__ import annotations

from .constraints import Constraint

SYSTEM_PROMPT = (
    "You are a careful assistant. Follow every constraint in the user message exactly. "
    "Satisfy all constraints simultaneously."
)


def constraint_block(constraints: list[Constraint]) -> str:
    lines = ["Constraints (all must be satisfied):"]
    for i, c in enumerate(constraints, 1):
        lines.append(f"{i}. [{c.id}] {c.text}")
    return "\n".join(lines)


def inst(q: str, constraints: list[Constraint]) -> str:
    """Natural-language instruction with query + inline constraints (paper's inst(q,C))."""
    return f"{q.strip()}\n\n{constraint_block(constraints)}"


def leave_one_out(q: str, constraints: list[Constraint], drop_id: str) -> str:
    kept = [c for c in constraints if c.id != drop_id]
    if not kept:
        return q.strip()
    return inst(q, kept)


def chat_messages(q: str, constraints: list[Constraint], *, drop_id: str | None = None) -> list[dict[str, str]]:
    if drop_id is None:
        user = inst(q, constraints)
    else:
        user = leave_one_out(q, constraints, drop_id)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def loo_contexts(q: str, constraints: list[Constraint]) -> dict[str, list[dict[str, str]]]:
    """Map context_key -> chat messages. 'full' plus one entry per constraint id."""
    out: dict[str, list[dict[str, str]]] = {"full": chat_messages(q, constraints)}
    for c in constraints:
        out[c.id] = chat_messages(q, constraints, drop_id=c.id)
    return out
