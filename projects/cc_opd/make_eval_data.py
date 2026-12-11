"""Write the frozen eval files the submission's eval_command reads.

Deterministic and CPU-only, so a rereun needs no token and no prep step:

* ``data/ifeval_eval.json`` — every google/IFEval prompt, exported once (needs the ``datasets``
  package or a local HF cache; run this once, commit the file).
* ``data/fresh_eval.json`` — 40 synthetic multi-constraint items from constraints.py, seed + 9999,
  the same slice prepare_offline_grpo_data.py puts in fresh_eval.json (CPU only).

Usage: python projects/cc_opd/make_eval_data.py [--num_fresh 40] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import generate_multi_constraint_dataset  # noqa: E402
from if_data import export_ifeval_json, load_ifeval_items  # noqa: E402

DATA = THIS_DIR / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the frozen eval files under projects/cc_opd/data.")
    parser.add_argument("--num_fresh", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42, help="training seed; fresh eval uses seed + 9999")
    parser.add_argument("--skip_ifeval", action="store_true", help="only rewrite fresh_eval.json")
    parser.add_argument("--ifeval_jsonl", type=str, default="",
                        help="local google/IFEval jsonl (ifeval_input_data.jsonl) to avoid the datasets package")
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    if not args.skip_ifeval:
        source = args.ifeval_jsonl or "google/IFEval"
        items = load_ifeval_items(source)
        export_ifeval_json(items, DATA / "ifeval_eval.json")
        print(f"wrote {len(items)} IFEval items to {DATA / 'ifeval_eval.json'}")

    fresh = generate_multi_constraint_dataset(args.num_fresh, seed=args.seed + 9999)
    payload = {"model": "synthetic", "seed": args.seed + 9999, "examples": [ex.to_dict() for ex in fresh]}
    path = DATA / "fresh_eval.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(fresh)} fresh items to {path}")


if __name__ == "__main__":
    main()
