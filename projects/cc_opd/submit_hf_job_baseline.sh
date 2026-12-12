#!/usr/bin/env bash
# Baseline sweep over candidate models: tokenless-download probe + IFEval/fresh_eval at batch 16.
# No prep, no training; the job exits when the sweep is done.
#
# Usage: HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_baseline.sh [flavor]
set -euo pipefail
cd "$(dirname "$0")/../.."

FLAVOR="${1:-h200}"
DATA_REPO="${CC_OPD_DATA_REPO:-ThanhHung2234/ccopd-hf-trial-data}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-baseline-sweep" \
  --flavor "$FLAVOR" \
  --timeout 4h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_BASELINE_BATCH_SIZE="${CC_OPD_BASELINE_BATCH_SIZE:-16}" \
  -e CC_OPD_BASELINE_MAX_NEW_TOKENS="${CC_OPD_BASELINE_MAX_NEW_TOKENS:-768}" \
  -e CC_OPD_BASELINE_SEED="${CC_OPD_BASELINE_SEED:-42}" \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_baseline_models.py
