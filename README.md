# Halo FT: Offline CC-OPD (Multi-Constraint Instruction Following)

Port of **CC-OPD** (Zheng et al., EMNLP 2026) to an offline Halo pipeline for track **`ft-hf`**.

- Paper: [Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following](https://aclanthology.org/2026.emnlp-main.1037/)
- Student: `Qwen/Qwen2.5-1.5B-Instruct`
- Teacher (frozen LOO scorer): `Qwen/Qwen2.5-7B-Instruct`

## Method (offline approximation)

1. Sample multi-constraint prompts \((q, C)\).
2. Student rollouts \(y \sim \pi(\cdot \mid q, C)\).
3. Teacher force-scores \(y\) under full \(C\) and each \(C\setminus\{c_i\}\).
4. \(\delta_i(t)=\log P_T(y_t\mid C)-\log P_T(y_t\mid C\setminus\{c_i\})\);
   \(\Delta=\sum_t\mathrm{clip}(\sum_i\delta_i(t),-c,+c)\).
5. Sequence reward \(r = r_{\mathrm{OPD}} + \lambda\Delta/L + w\cdot\mathrm{pass\_rate}\).
6. Train with Halo **offline GRPO**.

Defaults: \(\lambda=2\), \(c=5\).

## Quick start (mock / CI)

```bash
cd /Users/truongcongcuong/Desktop/experiments/halo-ft-cc-opd
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/run_pipeline.sh --backend mock --train 64 --eval 16 --smoke 8
pytest -q
```

## Real models (GPU / Modal)

```bash
pip install -e ".[dev,torch]"
bash scripts/run_pipeline.sh --backend hf \
  --student Qwen/Qwen2.5-1.5B-Instruct \
  --teacher Qwen/Qwen2.5-7B-Instruct
# then in halo-private:
bash scripts/prepare_halo_private.sh /path/to/halo-private
whitehalo launch grpo/offline examples/grpo/offline/qwen/offline_grpo_qwen25_1p5b_ccopd.yaml -n 8 -- --report_to=none
```

## Layout

| Path | Role |
|------|------|
| `src/cc_opd/` | constraints, data, rollouts, LOO scoring, Halo export, eval |
| `configs/halo/` | SFT + offline GRPO YAMLs |
| `competition/` | `submission.yaml` + `SUBMISSION.md` |
| `scripts/` | pipeline, eval, halo-private prep |
