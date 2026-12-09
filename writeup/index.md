# Offline CC-OPD for Multi-Constraint IF

**Track:** `ft-hf` · Halo 1.3.0  
**Paper:** [Zheng et al., EMNLP 2026 — CC-OPD](https://aclanthology.org/2026.emnlp-main.1037/)

## Problem

Multi-constraint instruction following fails under **constraint dilution**: a full-context teacher spreads probability across many simultaneous requirements.

## Method

Offline port of CC-OPD:

1. Student rollouts under full \(C\)
2. Frozen teacher LOO force-scoring
3. Sequence reward \(r_{\mathrm{OPD}}+\lambda\Delta/L+w\cdot\mathrm{pass\_rate}\)
4. Halo offline GRPO on `Qwen2.5-1.5B-Instruct`

## Results

Fill after GPU runs. Mock pipeline validates data/reward export.

## Reproduce

See `competition/SUBMISSION.md` and `README.md`.
