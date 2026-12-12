#!/usr/bin/env bash
# General-capability spot check (gsm8k math + mmlu knowledge) for the base model and an adapter,
# both with the same batched greedy decoder. Publishes two json files to the data repo.
#
# Usage: HF_TOKEN=hf_... ./projects/cc_opd/submit_hf_job_general.sh [adapter_repo] [limit] [flavor]
set -euo pipefail
cd "$(dirname "$0")/../.."

ADAPTER="${1:-ThanhHung2234/ccopd-qwen3-4b-3ep-h200}"
LIMIT="${2:-100}"
FLAVOR="${3:-h200}"
DATA_REPO="${CC_OPD_DATA_REPO:-ThanhHung2234/ccopd-hf-trial-data}"
MODEL="${CC_OPD_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
: "${HF_TOKEN:?set HF_TOKEN to a token with the Jobs (write) permission}"

uvx --from "huggingface_hub>=1.8" hf jobs run --detach \
  --name "ccopd-general-check" \
  --flavor "$FLAVOR" \
  --timeout 3h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf \
  -v ./projects/cc_opd:/workspace/projects/cc_opd:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -lc "python projects/cc_opd/general_check.py --model_name_or_path $MODEL \
      --limit $LIMIT --batch_size 16 --label base --upload_repo $DATA_REPO \
      --output_json /tmp/gc_base.json && \
    python projects/cc_opd/general_check.py --model_name_or_path $MODEL \
      --adapter_path $ADAPTER --limit $LIMIT --batch_size 16 --label ep3 --upload_repo $DATA_REPO \
      --output_json /tmp/gc_ep3.json"
