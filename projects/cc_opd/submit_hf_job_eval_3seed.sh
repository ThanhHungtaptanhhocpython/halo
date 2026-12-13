#!/usr/bin/env bash
# 3-seed IFEval + GSM8K + MMLU for a base model or Hub adapter (paper temp 0.6).
#
# Usage:
#   HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_eval_3seed.sh [adapter|base] [flavor] [timeout]
# Defaults: adapter (scale Hub LoRA), h200, 4h.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE="${1:-adapter}"
FLAVOR="${2:-h200}"
TIMEOUT="${3:-4h}"
USER_NS="${HF_USER:-cuongquangnam}"
EVAL_REPO="${CC_OPD_EVAL_REPO:-${USER_NS}/ccopd-ministral3-3b-scale-evals}"
MODEL="${CC_OPD_MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

if [[ "$MODE" == "base" ]]; then
  NAME="${CC_OPD_EVAL_NAME:-base}"
  ADAPTER=""
  JOB_NAME="ccopd-ministral3-eval-base-${FLAVOR}"
else
  NAME="${CC_OPD_EVAL_NAME:-scale}"
  ADAPTER="${CC_OPD_ADAPTER:-${USER_NS}/ccopd-ministral3-3b-scale-adapter}"
  JOB_NAME="ccopd-ministral3-eval-scale-${FLAVOR}"
fi

ARGS=(
  --name "$JOB_NAME"
  --flavor "$FLAVOR"
  --timeout "$TIMEOUT"
  --secrets HF_TOKEN
  -e HF_HOME=/tmp/hf
  -e CC_OPD_EVAL_REPO="$EVAL_REPO"
  -e CC_OPD_EVAL_NAME="$NAME"
  -e CC_OPD_MODEL="$MODEL"
  -e CC_OPD_SEEDS="${CC_OPD_SEEDS:-0,1,2}"
  -e CC_OPD_EVAL_ARGS="${CC_OPD_EVAL_ARGS:---tasks ifeval,gsm8k,mmlu --temperature 0.6 --top_p 1.0 --max_new_tokens 1024}"
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro
)
if [[ -n "$ADAPTER" ]]; then
  ARGS+=(-e CC_OPD_ADAPTER="$ADAPTER")
fi

uvx --from "huggingface_hub>=1.8" hf jobs run --detach "${ARGS[@]}" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_eval.py

echo "Poll:  uvx --from huggingface_hub>=1.8 hf jobs ps"
echo "Evals: https://huggingface.co/datasets/${EVAL_REPO}"
