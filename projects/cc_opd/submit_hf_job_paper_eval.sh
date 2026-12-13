#!/usr/bin/env bash
# Paper-suite eval on H200: IFBench (official) + LLM-judged benches (Mistral).
# Loads MISTRAL_API_KEY from repo-root .env (never committed).
#
# Usage:
#   ./projects/cc_opd/submit_hf_job_paper_eval.sh [adapter|base|both] [flavor] [timeout] [tasks]
# Defaults: both, h200, 6h, all six paper benches beyond IFEval
#
# Examples:
#   ./projects/cc_opd/submit_hf_job_paper_eval.sh base h200 3h ifbench
#   ./projects/cc_opd/submit_hf_job_paper_eval.sh both h200 6h complexbench,infobench,followbench
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE="${1:-both}"
FLAVOR="${2:-h200}"
TIMEOUT="${3:-6h}"
TASKS="${4:-ifbench,muldimif,cfbench,complexbench,infobench,followbench}"
USER_NS="${HF_USER:-cuongquangnam}"
EVAL_REPO="${CC_OPD_EVAL_REPO:-${USER_NS}/ccopd-ministral3-3b-paper-evals}"
MODEL="${CC_OPD_MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}"
ADAPTER="${CC_OPD_ADAPTER:-${USER_NS}/ccopd-ministral3-3b-scale-adapter}"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
: "${HF_TOKEN:?set HF_TOKEN}"
: "${MISTRAL_API_KEY:?set MISTRAL_API_KEY in .env}"

case "$MODE" in
  base)
    TARGETS=base
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-eval-base-${FLAVOR}"
    ;;
  adapter|scale)
    TARGETS=adapter
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-eval-scale-${FLAVOR}"
    ;;
  both)
    TARGETS=base,adapter
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-eval-both-${FLAVOR}"
    ;;
  *)
    echo "mode must be base|adapter|both, got: $MODE" >&2
    exit 1
    ;;
esac

ARGS=(
  --name "$JOB_NAME"
  --flavor "$FLAVOR"
  --timeout "$TIMEOUT"
  --secrets HF_TOKEN
  --secrets MISTRAL_API_KEY
  -e HF_HOME=/tmp/hf
  -e CC_OPD_EVAL_REPO="$EVAL_REPO"
  -e CC_OPD_EVAL_NAME="$NAME"
  -e CC_OPD_MODEL="$MODEL"
  -e CC_OPD_PAPER_TASKS="$TASKS"
  -e CC_OPD_EVAL_TARGETS="$TARGETS"
  -e CC_OPD_SEEDS="${CC_OPD_SEEDS:-0}"
  -e CC_OPD_EVAL_ARGS="${CC_OPD_EVAL_ARGS:---temperature 0.6 --top_p 1.0 --max_new_tokens 1024 --n_samples 1 --batch_size 16}"
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro
)
if [[ "$TARGETS" == *adapter* ]]; then
  ARGS+=(-e CC_OPD_ADAPTER="$ADAPTER")
fi

uvx --from "huggingface_hub>=1.8" hf jobs run --detach "${ARGS[@]}" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_paper_eval.py

echo "Poll: uvx --from huggingface_hub>=1.8 hf jobs ps"
echo "Evals: https://huggingface.co/datasets/${EVAL_REPO}"
echo "Targets: $TARGETS  Tasks: $TASKS"
