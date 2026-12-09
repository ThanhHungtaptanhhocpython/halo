#!/usr/bin/env bash
# Offline CC-OPD data pipeline: generate → rollout → LOO score → Halo export
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

BACKEND=mock
STUDENT=Qwen/Qwen2.5-1.5B-Instruct
TEACHER=Qwen/Qwen2.5-7B-Instruct
TRAIN=2000
EVAL=200
SMOKE=50
N_COMP=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --student) STUDENT="$2"; shift 2 ;;
    --teacher) TEACHER="$2"; shift 2 ;;
    --train) TRAIN="$2"; shift 2 ;;
    --eval) EVAL="$2"; shift 2 ;;
    --smoke) SMOKE="$2"; shift 2 ;;
    --n-completions) N_COMP="$2"; shift 2 ;;
    *) echo "Unknown: $1" >&2; exit 2 ;;
  esac
done

python -m cc_opd generate --out data/raw --train "$TRAIN" --eval "$EVAL" --smoke "$SMOKE"

for SPLIT in train eval smoke; do
  LIMIT_ARGS=()
  if [[ "$BACKEND" == "hf" && "$SPLIT" == "train" ]]; then
    :
  fi
  python -m cc_opd rollout \
    --data data/raw \
    --split "$SPLIT" \
    --backend "$BACKEND" \
    --model "$STUDENT" \
    --n-completions "$N_COMP" \
    --out "data/rollouts/${SPLIT}_${BACKEND}.jsonl"

  python -m cc_opd loo \
    --rollouts "data/rollouts/${SPLIT}_${BACKEND}.jsonl" \
    --out "data/rollouts/${SPLIT}_${BACKEND}_scored.jsonl" \
    --backend "$BACKEND" \
    --teacher "$TEACHER" \
    --lambda 2 \
    --clip 5

  python -m cc_opd export \
    --scored "data/rollouts/${SPLIT}_${BACKEND}_scored.jsonl" \
    --export-dir data/exports \
    --split "$SPLIT"
done

echo "Pipeline complete (backend=$BACKEND)."
ls -la data/exports
