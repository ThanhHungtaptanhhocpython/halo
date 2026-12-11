#!/usr/bin/env bash
# Eval-only sweep: score the base model and the adapters already on the Hub with one decoder config.
# No training, no prep. Order matters: whatever finishes first is in the report even if a later target dies.
#
# Usage: HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_eval.sh ["base=,ep1=...,ep3=..."] [flavor]
set -euo pipefail
cd "$(dirname "$0")/../.."

TARGETS="${1:-base=,ep3=ThanhHung2234/ccopd-qwen3-4b-3ep-h200,ep1=ThanhHung2234/ccopd-qwen3-4b-h200-adapter}"
FLAVOR="${2:-h200}"
DATA_REPO="${CC_OPD_DATA_REPO:-ThanhHung2234/ccopd-hf-trial-data}"
REPORT_REPO="${CC_OPD_REPORT_REPO:-ThanhHung2234/ccopd-qwen3-4b-3ep-h200}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-eval-bs16" \
  --flavor "$FLAVOR" \
  --timeout 4h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_MODEL="${CC_OPD_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_REPORT_REPO="$REPORT_REPO" \
  -e CC_OPD_EVAL_TARGETS="$TARGETS" \
  -e CC_OPD_EVAL_BATCH_SIZE="${CC_OPD_EVAL_BATCH_SIZE:-16}" \
  -e CC_OPD_EVAL_MAX_NEW_TOKENS="${CC_OPD_EVAL_MAX_NEW_TOKENS:-768}" \
  -e CC_OPD_SEED="${CC_OPD_SEED:-42}" \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_eval_only.py
