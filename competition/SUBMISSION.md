# Submission: Offline CC-OPD for Multi-Constraint Instruction Following

**Track:** `ft-hf`  
**Branch:** `ft-hf-cc-opd`  
**Team lead:** @REPLACE_GITHUB_HANDLE

## What we did

We port **CC-OPD** (Zheng et al., EMNLP 2026) to an offline Halo pipeline for multi-constraint instruction following.

- Student: `Qwen/Qwen2.5-1.5B-Instruct`
- Frozen teacher for leave-one-out scoring: `Qwen/Qwen2.5-7B-Instruct`
- Method: student rollouts under full constraint set \(C\); teacher force-scores the same completion under \(C\) and each \(C\setminus\{c_i\}\); sequence reward \(r_{\mathrm{OPD}}+\lambda\Delta/L+w\cdot\mathrm{pass\_rate}\); Halo offline GRPO.

Paper: https://aclanthology.org/2026.emnlp-main.1037/

## Why

Vanilla full-context distillation suffers **constraint dilution** when many constraints are active. Leave-one-out teacher contrasts restore per-constraint signal without an external verifier during the LOO term (we keep a light rule-based pass-rate anchor for competition metrics).

## Reproduce

```bash
pip install -e ".[dev]"
bash scripts/run_pipeline.sh --backend mock --train 64 --eval 16 --smoke 8   # CI
# GPU:
bash scripts/run_pipeline.sh --backend hf
bash scripts/prepare_halo_private.sh /path/to/halo-private
whitehalo launch grpo/offline examples/grpo/offline/qwen/offline_grpo_qwen25_1p5b_ccopd.yaml -n 1 -- --report_to=none
bash scripts/eval_three_seeds.sh --split eval --preds artifacts/preds/model.jsonl
```

## Metrics

- Mean constraint pass rate
- All-constraints-pass rate
- Hard bucket (\(|C|\ge 5\)) pass rates

## Platforms used

- Hugging Face Hub (models + datasets)
- Modal / HF Jobs / AWS (training GPUs)
- Lovable / HF Space (writeup)

## Builds on

Zheng et al., 2026, CC-OPD; Halo 1.3.0; Qwen2.5.
