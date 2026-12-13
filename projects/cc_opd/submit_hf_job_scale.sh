#!/usr/bin/env bash
# Scale-up CC-OPD on Ministral-3-3B (ft-mistral): more IF data + 2 epochs, same v2 scoring knobs.
# Image ships Halo 1.3.0 at /workspace; this folder is mounted over /workspace/projects/cc_opd.
#
# v2 launch template (from competition/writeup_draft.md + teacher14b-v2 timings):
#   teacher=Ministral-3-14B, constraint_weight=4.0, distill_weight=1.0,
#   max_new_tokens=768, gen_batch_prompts=32, flavor=h200, image=halo:hopper-1.3.0
#
# Usage:
#   HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_scale.sh [flavor] [timeout] [num_if]
# Defaults: h200, 6h, 4000 IF prompts (fallback: pass 3000 as the third arg).
set -euo pipefail
cd "$(dirname "$0")/../.."

FLAVOR="${1:-h200}"
TIMEOUT="${2:-6h}"
NUM_IF="${3:-${CC_OPD_NUM_IF:-4000}}"
USER_NS="${HF_USER:-cuongquangnam}"
MODEL_REPO="${CC_OPD_MODEL_REPO:-${USER_NS}/ccopd-ministral3-3b-scale-adapter}"
DATA_REPO="${CC_OPD_DATA_REPO:-${USER_NS}/ccopd-ministral3-3b-scale-data}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-ministral3-scale-if${NUM_IF}-${FLAVOR}" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_MODEL_REPO="$MODEL_REPO" \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_MODEL="${CC_OPD_MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}" \
  -e CC_OPD_TEACHER="${CC_OPD_TEACHER:-mistralai/Ministral-3-14B-Instruct-2512-BF16}" \
  -e CC_OPD_CONFIG="${CC_OPD_CONFIG:-projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml}" \
  -e CC_OPD_NUM_IF="$NUM_IF" \
  -e CC_OPD_NUM_SYNTHETIC="${CC_OPD_NUM_SYNTHETIC:-200}" \
  -e CC_OPD_NUM_FRESH="${CC_OPD_NUM_FRESH:-40}" \
  -e CC_OPD_GROUP_SIZE="${CC_OPD_GROUP_SIZE:-8}" \
  -e CC_OPD_MAX_NEW_TOKENS="${CC_OPD_MAX_NEW_TOKENS:-768}" \
  -e CC_OPD_EVAL_MAX_NEW_TOKENS="${CC_OPD_EVAL_MAX_NEW_TOKENS:-1024}" \
  -e CC_OPD_GEN_BATCH_PROMPTS="${CC_OPD_GEN_BATCH_PROMPTS:-32}" \
  -e CC_OPD_CONSTRAINT_WEIGHT="${CC_OPD_CONSTRAINT_WEIGHT:-4.0}" \
  -e CC_OPD_DISTILL_WEIGHT="${CC_OPD_DISTILL_WEIGHT:-1.0}" \
  -e CC_OPD_SEED="${CC_OPD_SEED:-42}" \
  -e CC_OPD_EXTRA_TRAIN_ARGS="${CC_OPD_EXTRA_TRAIN_ARGS:---num_train_epochs=2 --warmup_steps=20}" \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_run.py

echo "Poll:  uvx --from huggingface_hub>=1.8 hf jobs ps"
echo "Logs:  uvx --from huggingface_hub>=1.8 hf jobs logs <job-id>"
echo "Report uploads to https://huggingface.co/${MODEL_REPO}/blob/main/report.json"
echo "Kill criterion: if prep < ~18 prompts/min after 30 min, cancel and relaunch with NUM_IF=3000"
