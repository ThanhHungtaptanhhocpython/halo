#!/usr/bin/env bash
# Eval contract: 3 seeds over the same preds JSONL (id, text).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SPLIT=eval
PREDS=""
DATA=""
OUT_DIR=artifacts/eval

while [[ $# -gt 0 ]]; do
  case "$1" in
    --split) SPLIT="$2"; shift 2 ;;
    --preds) PREDS="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$PREDS" ]]; then
  echo "Need --preds JSONL with {id, text}" >&2
  exit 2
fi
DATA="${DATA:-data/raw/${SPLIT}.jsonl}"
mkdir -p "$OUT_DIR"

for SEED in 0 1 2; do
  python -m cc_opd eval \
    --data "$DATA" \
    --preds "$PREDS" \
    --seed "$SEED" \
    --out "$OUT_DIR/${SPLIT}_seed${SEED}.json"
done

python - "$OUT_DIR" "$SPLIT" <<'PY'
import json, sys
from pathlib import Path
out_dir, split = Path(sys.argv[1]), sys.argv[2]
rows = []
for seed in (0, 1, 2):
    obj = json.loads((out_dir / f"{split}_seed{seed}.json").read_text())
    rows.append({k: obj[k] for k in obj if k != "results"})
agg = {
    "split": split,
    "repeats": 3,
    "mean_pass_rate": sum(r["mean_pass_rate"] for r in rows) / 3,
    "all_constraints_pass_rate": sum(r["all_constraints_pass_rate"] for r in rows) / 3,
    "hard_mean_pass_rate": (
        None
        if any(r["hard_mean_pass_rate"] is None for r in rows)
        else sum(r["hard_mean_pass_rate"] for r in rows) / 3
    ),
    "seeds": rows,
}
(out_dir / f"{split}_aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")
print(json.dumps(agg, indent=2))
PY
