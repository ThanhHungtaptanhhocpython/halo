"""Exact and near-duplicate check between the CC-OPD training prompts and google/IFEval.

Reports exact matches after normalization, prompts sharing any n-gram with an IFEval prompt, and, for those,
the highest character-level similarity to any IFEval prompt. Shared n-grams are expected: the training prompts
reuse IFEval's constraint phrasings ("in all lowercase letters, no capital letters are allowed").

    python projects/cc_opd/check_overlap.py --train <train.jsonl or Hub dataset id>
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from difflib import SequenceMatcher
from pathlib import Path

from datasets import load_dataset

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from if_data import load_ifeval_items  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _grams(text: str, n: int) -> set[str]:
    words = _norm(text).split()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _load_train_prompts(source: str) -> list[str]:
    if Path(source).exists():
        rows = [json.loads(line) for line in Path(source).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = list(load_dataset(source, split="train"))
    return [row["prompt"][0]["content"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", required=True, help="train.jsonl path or Hub dataset id")
    parser.add_argument("--ifeval", default="google/IFEval")
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--near_threshold", type=float, default=0.8)
    args = parser.parse_args()

    train = _load_train_prompts(args.train)
    ifeval = [item["prompt"] for item in load_ifeval_items(args.ifeval)]
    ifeval_norm = [_norm(t) for t in ifeval]
    ifeval_grams = set().union(*(_grams(t, args.ngram) for t in ifeval))

    exact = len({_norm(t) for t in train} & set(ifeval_norm))
    sharing = [t for t in train if _grams(t, args.ngram) & ifeval_grams]
    best = [max(SequenceMatcher(None, _norm(t), other).ratio() for other in ifeval_norm) for t in sharing]
    report = {
        "train_prompts": len(train),
        "ifeval_prompts": len(ifeval),
        "exact_duplicates": exact,
        f"sharing_a_{args.ngram}gram": len(sharing),
        "max_similarity_of_those": round(max(best), 3) if best else 0.0,
        "mean_similarity_of_those": round(statistics.mean(best), 3) if best else 0.0,
        f"near_duplicates_over_{args.near_threshold}": sum(b > args.near_threshold for b in best),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
