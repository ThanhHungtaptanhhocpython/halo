#!/usr/bin/env bash
# Paper-suite eval on H200: IFBench (official) + LLM-judged benches (Mistral).
# Loads keys from repo-root .env (never committed).
#
# Usage:
#   ./projects/cc_opd/submit_hf_job_paper_eval.sh [mode] [flavor] [timeout] [tasks]
# mode: adapter|base|both|base-gen|adapter-gen|both-gen
# Defaults: both, h200, 6h, all six paper benches beyond IFEval
#
# Examples:
#   ./projects/cc_opd/submit_hf_job_paper_eval.sh base-gen h200 4h ifbench,muldimif,cfbench
#   # then locally: python projects/cc_opd/judge_paper_gens.py --gens_name paper_base_seed0.gens.json ...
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
PAPER_MODE=full

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
: "${HF_TOKEN:?set HF_TOKEN}"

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
  base-gen)
    TARGETS=base
    PAPER_MODE=generate
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-gen-base-${FLAVOR}"
    ;;
  adapter-gen|scale-gen)
    TARGETS=adapter
    PAPER_MODE=generate
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-gen-scale-${FLAVOR}"
    ;;
  both-gen)
    TARGETS=base,adapter
    PAPER_MODE=generate
    NAME="${CC_OPD_EVAL_NAME:-paper}"
    JOB_NAME="ccopd-paper-gen-both-${FLAVOR}"
    ;;
  *)
    echo "mode must be base|adapter|both|base-gen|adapter-gen|both-gen, got: $MODE" >&2
    exit 1
    ;;
esac

if [[ "$PAPER_MODE" != "generate" ]]; then
  : "${MISTRAL_API_KEY:?set MISTRAL_API_KEY in .env}"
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
  -e CC_OPD_PAPER_TASKS="$TASKS"
  -e CC_OPD_EVAL_TARGETS="$TARGETS"
  -e CC_OPD_PAPER_MODE="$PAPER_MODE"
  -e CC_OPD_SEEDS="${CC_OPD_SEEDS:-0}"
  -e CC_OPD_EVAL_ARGS="${CC_OPD_EVAL_ARGS:---temperature 0.6 --top_p 1.0 --max_new_tokens 1024 --n_samples 1 --batch_size 16}"
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro
)
if [[ "$PAPER_MODE" != "generate" ]]; then
  ARGS+=(--secrets MISTRAL_API_KEY)
fi
if [[ "$TARGETS" == *adapter* ]]; then
  ARGS+=(-e CC_OPD_ADAPTER="$ADAPTER")
fi

uvx --from "huggingface_hub>=1.8" hf jobs run --detach "${ARGS[@]}" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_paper_eval.py

echo "Poll: uvx --from huggingface_hub>=1.8 hf jobs ps"
echo "Evals: https://huggingface.co/datasets/${EVAL_REPO}"
echo "Targets: $TARGETS  Mode: $PAPER_MODE  Tasks: $TASKS"
if [[ "$PAPER_MODE" == "generate" ]]; then
  echo "After gens upload, judge locally:"
  echo "  source .env && python projects/cc_opd/judge_paper_gens.py --gens_name ${NAME}_base_seed0.gens.json --tasks $TASKS --output_json projects/cc_opd/results/${NAME}_base_seed0.json --upload"
fi
