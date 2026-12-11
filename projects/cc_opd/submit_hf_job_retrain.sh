#!/usr/bin/env bash
# Retrain from the FROZEN prep output (no rollout pass) and eval with the batched decoder.
# Reuses ThanhHung2234/ccopd-hf-trial-data (train.jsonl + fresh_eval.json + ifeval_eval.json).
#
# Usage: HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_retrain.sh [epochs] [adapter_repo] [flavor]
set -euo pipefail
cd "$(dirname "$0")/../.."

EPOCHS="${1:-3.0}"
MODEL_REPO="${2:-ThanhHung2234/ccopd-qwen3-4b-3ep-h200}"
FLAVOR="${3:-h200}"
DATA_REPO="${CC_OPD_DATA_REPO:-ThanhHung2234/ccopd-hf-trial-data}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"
NAME_EP="${EPOCHS//./p}"   # HF Job names only allow [a-zA-Z0-9_-]

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-qwen3-4b-${NAME_EP}ep" \
  --flavor "$FLAVOR" \
  --timeout 4h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_MODEL_REPO="$MODEL_REPO" \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_MODEL="${CC_OPD_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  -e CC_OPD_CONFIG="${CC_OPD_CONFIG:-projects/cc_opd/cc_opd_offline_grpo_submit.yaml}" \
  -e CC_OPD_SKIP_PREP=1 \
  -e CC_OPD_SKIP_EVAL_BASE=1 \
  -e CC_OPD_EPOCHS="$EPOCHS" \
  -e CC_OPD_SEED="${CC_OPD_SEED:-42}" \
  -e CC_OPD_EVAL_BATCH_SIZE="${CC_OPD_EVAL_BATCH_SIZE:-16}" \
  -e CC_OPD_EVAL_MAX_NEW_TOKENS="${CC_OPD_EVAL_MAX_NEW_TOKENS:-768}" \
  -e CC_OPD_PARITY_CHECK="${CC_OPD_PARITY_CHECK:-8}" \
  -e CC_OPD_EXTRA_TRAIN_ARGS="${CC_OPD_EXTRA_TRAIN_ARGS:-}" \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_run.py
