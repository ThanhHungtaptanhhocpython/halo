#!/usr/bin/env bash
# Submit the CC-OPD offline trial (Qwen3-4B, track ft-hf) as one HF Job on H200.
# Needs a token with the Jobs permission (write) — a fine-grained token without it gets 403:
#   https://huggingface.co/settings/tokens  ->  "Jobs" = Write (+ Read to poll with `hf jobs ps/logs`)
# The image ships Halo 1.3.0 at /workspace; this script mounts this folder over
# /workspace/projects/cc_opd so the job runs THIS branch's cc_opd code.
#
# Usage: HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job.sh [flavor] [timeout]
set -euo pipefail
cd "$(dirname "$0")/../.."

FLAVOR="${1:-h200}"
TIMEOUT="${2:-6h}"
MODEL_REPO="${CC_OPD_MODEL_REPO:-ThanhHung2234/ccopd-qwen3-4b-h200-adapter}"
DATA_REPO="${CC_OPD_DATA_REPO:-ThanhHung2234/ccopd-hf-trial-data}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-qwen3-4b-${FLAVOR}" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_MODEL_REPO="$MODEL_REPO" \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_MODEL="${CC_OPD_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  -e CC_OPD_CONFIG="${CC_OPD_CONFIG:-projects/cc_opd/cc_opd_offline_grpo_hf.yaml}" \
  -e CC_OPD_NUM_IF="${CC_OPD_NUM_IF:-500}" \
  -e CC_OPD_NUM_SYNTHETIC="${CC_OPD_NUM_SYNTHETIC:-200}" \
  -e CC_OPD_NUM_FRESH="${CC_OPD_NUM_FRESH:-40}" \
  -e CC_OPD_MAX_NEW_TOKENS="${CC_OPD_MAX_NEW_TOKENS:-192}" \
  -e CC_OPD_EVAL_MAX_NEW_TOKENS="${CC_OPD_EVAL_MAX_NEW_TOKENS:-1024}" \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_run.py

# Poll:  uvx --from "huggingface_hub>=1.8" hf jobs ps
#        uvx --from "huggingface_hub>=1.8" hf jobs logs <job-id>
