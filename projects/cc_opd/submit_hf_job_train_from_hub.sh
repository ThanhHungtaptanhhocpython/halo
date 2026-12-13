#!/usr/bin/env bash
# Resume after a successful prep: skip scoring, train + eval on Hub data.
# Checkpoints upload every save_steps (yaml: 500, keep last 2) so a timeout leaves adapters on Hub.
# To resume after a kill: CC_OPD_RESUME_CHECKPOINT=checkpoint-1500 ./submit_hf_job_train_from_hub.sh h200 5h
#
# Usage:
#   HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_train_from_hub.sh [flavor] [timeout]
# Defaults: h200, 5h.
set -euo pipefail
cd "$(dirname "$0")/../.."

FLAVOR="${1:-h200}"
TIMEOUT="${2:-5h}"
USER_NS="${HF_USER:-cuongquangnam}"
MODEL_REPO="${CC_OPD_MODEL_REPO:-${USER_NS}/ccopd-ministral3-3b-scale-adapter}"
DATA_REPO="${CC_OPD_DATA_REPO:-${USER_NS}/ccopd-ministral3-3b-scale-data}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

EXTRA_ENV=()
if [[ -n "${CC_OPD_RESUME_CHECKPOINT:-}" ]]; then
  EXTRA_ENV+=(-e "CC_OPD_RESUME_CHECKPOINT=${CC_OPD_RESUME_CHECKPOINT}")
fi

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-ministral3-scale-train-${FLAVOR}" \
  --flavor "$FLAVOR" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -e CC_OPD_SKIP_PREP=1 \
  -e CC_OPD_MODEL_REPO="$MODEL_REPO" \
  -e CC_OPD_DATA_REPO="$DATA_REPO" \
  -e CC_OPD_MODEL="${CC_OPD_MODEL:-mistralai/Ministral-3-3B-Instruct-2512-BF16}" \
  -e CC_OPD_CONFIG="${CC_OPD_CONFIG:-projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml}" \
  -e CC_OPD_EVAL_MAX_NEW_TOKENS="${CC_OPD_EVAL_MAX_NEW_TOKENS:-1024}" \
  -e CC_OPD_SEED="${CC_OPD_SEED:-42}" \
  -e CC_OPD_EXTRA_TRAIN_ARGS="${CC_OPD_EXTRA_TRAIN_ARGS:---num_train_epochs=2 --warmup_steps=20}" \
  ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  python projects/cc_opd/hf_job_run.py

echo "Poll:  uvx --from huggingface_hub>=1.8 hf jobs ps"
echo "Logs:  uvx --from huggingface_hub>=1.8 hf jobs logs <job-id>"
echo "Report uploads to https://huggingface.co/${MODEL_REPO}/blob/main/report.json"
