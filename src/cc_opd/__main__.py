from __future__ import annotations

import sys

from .cli import eval_main, export_main, generate_main, loo_main, rollout_main


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python -m cc_opd {generate|rollout|loo|export|eval} [args...]")
        raise SystemExit(0)
    cmd, *rest = sys.argv[1:]
    dispatch = {
        "generate": generate_main,
        "rollout": rollout_main,
        "loo": loo_main,
        "export": export_main,
        "eval": eval_main,
    }
    if cmd not in dispatch:
        raise SystemExit(f"unknown command: {cmd}")
    dispatch[cmd](rest)


if __name__ == "__main__":
    main()
