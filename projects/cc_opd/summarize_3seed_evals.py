#!/usr/bin/env python3
"""Build results/<tag>-3seed/summary.json from Hub eval jsons (and optional v2 base numbers)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files


def _metrics(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {}
    if "ifeval" in raw:
        out["ifeval_strict"] = raw["ifeval"]["prompt_strict_accuracy"]
        out["ifeval_instruction"] = raw["ifeval"]["instruction_accuracy"]
    if "gsm8k" in raw:
        out["gsm8k"] = raw["gsm8k"].get("accuracy", raw["gsm8k"].get("exact_match"))
    if "mmlu" in raw:
        out["mmlu"] = raw["mmlu"].get("accuracy", raw["mmlu"].get("exact_match"))
    return out


def _summary(per_seed: dict[str, dict]) -> dict:
    keys = sorted({k for m in per_seed.values() for k in m})
    out = {}
    for key in keys:
        vals = [per_seed[s][key] for s in sorted(per_seed) if key in per_seed[s] and per_seed[s][key] is not None]
        if not vals:
            continue
        out[key] = {
            "mean": round(statistics.mean(vals), 2),
            "std": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 2),
        }
    return out


def _download_prefix(repo: str, prefix: str, dest: Path) -> dict[str, dict]:
    dest.mkdir(parents=True, exist_ok=True)
    per_seed: dict[str, dict] = {}
    files = list_repo_files(repo, repo_type="dataset")
    for name in files:
        if not name.startswith(f"{prefix}_seed") or not name.endswith(".json"):
            continue
        seed = name[len(prefix) + 5 : -5]  # after "{prefix}_seed"
        local = Path(hf_hub_download(repo, name, repo_type="dataset"))
        target = dest / name
        target.write_text(local.read_text(encoding="utf-8"), encoding="utf-8")
        per_seed[seed] = _metrics(target)
    return per_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_repo", default="cuongquangnam/ccopd-ministral3-3b-scale-evals")
    parser.add_argument("--scale_prefix", default="scale")
    parser.add_argument("--base_prefix", default="", help="if set, also pull base_* from the same repo")
    parser.add_argument(
        "--reuse_v2_base",
        action="store_true",
        help="copy base block from results/ministral3-3b-v2-3seed/summary.json",
    )
    parser.add_argument("--tag", default="ministral3-3b-scale-3seed")
    parser.add_argument("--out_root", type=Path, default=Path("projects/cc_opd/results"))
    args = parser.parse_args()

    out_dir = args.out_root / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    models: dict = {}

    if args.reuse_v2_base:
        v2 = json.loads((args.out_root / "ministral3-3b-v2-3seed" / "summary.json").read_text(encoding="utf-8"))
        models["base"] = v2["models"]["base"]

    if args.base_prefix:
        per = _download_prefix(args.eval_repo, args.base_prefix, out_dir)
        models["base"] = {"per_seed": per, "summary": _summary(per)}

    scale = _download_prefix(args.eval_repo, args.scale_prefix, out_dir)
    if not scale:
        raise SystemExit(f"no {args.scale_prefix}_seed*.json in {args.eval_repo}")
    models["scale"] = {"per_seed": scale, "summary": _summary(scale)}

    payload = {
        "setting": (
            "eval_cc_opd.py, temperature 0.6, top_p 1.0, max 1024 new tokens, 1x H200; "
            f"full outputs in HF dataset {args.eval_repo}; "
            "scale = cuongquangnam/ccopd-ministral3-3b-scale-adapter (2 epochs, ~3332 groups)"
        ),
        "models": models,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
