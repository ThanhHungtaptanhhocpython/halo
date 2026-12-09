#!/usr/bin/env bash
# Copy CC-OPD configs + exports into a Halo competition checkout.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-}"
if [[ -z "$DEST" || ! -d "$DEST" ]]; then
  echo "Usage: $0 /path/to/halo-private" >&2
  exit 2
fi
if [[ ! -d "$DEST/competition" ]]; then
  echo "Missing competition/ — use a competition-branch checkout" >&2
  exit 2
fi

mkdir -p \
  "$DEST/examples/sft/qwen" \
  "$DEST/examples/grpo/offline/qwen" \
  "$DEST/data/cc_opd" \
  "$DEST/competition"

cp -f "$ROOT/configs/halo/sft_qwen25_1p5b_if_lora.yaml" "$DEST/examples/sft/qwen/"
cp -f "$ROOT/configs/halo/offline_grpo_qwen25_1p5b_ccopd.yaml" "$DEST/examples/grpo/offline/qwen/"
cp -R "$ROOT/data/exports" "$DEST/data/cc_opd/" 2>/dev/null || mkdir -p "$DEST/data/cc_opd/exports"
cp -f "$ROOT/competition/submission.yaml" "$DEST/competition/submission.yaml"
cp -f "$ROOT/competition/SUBMISSION.md" "$DEST/competition/SUBMISSION.md"

# Point dataset paths at halo-private layout
python - "$DEST" <<'PY'
from pathlib import Path
import sys
dest = Path(sys.argv[1])
repl = {
    "data/cc_opd/exports/sft_train.jsonl": "data/cc_opd/exports/sft_train.jsonl",
    "data/cc_opd/exports/offline_grpo_train.jsonl": "data/cc_opd/exports/offline_grpo_train.jsonl",
}
for path in list(dest.glob("examples/sft/qwen/*ccopd*")) + list(dest.glob("examples/grpo/offline/qwen/*ccopd*")):
    text = path.read_text()
    text = text.replace("data/cc_opd/exports/", "data/cc_opd/exports/")
    path.write_text(text)
print("Prepared", dest)
PY
