# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Best-use tracks: none
- Team lead: @ThanhHungtaptanhhocpython
- Branch of the public fork that holds the final code: duy/ft-mistral

## What changed and why

Ministral-3-3B follows most constraints in a multi-constraint prompt but often drops one, and IFEval's
prompt-level strict score counts such a prompt as failed. We post-trained it with Halo's offline GRPO
(`scripts/training/grpo/offline.py`, LoRA r16) on rewards built in `projects/cc_opd/prepare_offline_grpo_data.py`,
an offline variant of CC-OPD (EMNLP 2026). The 3B student samples 8 responses per prompt. Ministral-3-14B scores
each response under the full prompt and again with each constraint removed, and the clipped log-probability shift
gives per-constraint credit. Pure-Python constraint checks and a teacher-minus-student log-probability term are
added on top. No Halo code is changed: the work is the data pipeline, the reward, the recipe and the evaluation.

## Result

IFEval prompt-level strict accuracy, all 541 prompts, temperature 0.6, top-p 1.0, up to 1,024 new tokens, seeds
0, 1 and 2, one H200, training seed 42, scored by `projects/cc_opd/eval_cc_opd.py`:

- Base 51.76 ± 1.16, submitted checkpoint 54.53 ± 1.11 (+2.77; higher on every seed).
- Retraining with the same command gave 53.24 ± 0.81 (+1.48). The two adapters differ (mean cosine 0.85 of the
  LoRA updates) although their loss curves match, from bf16 GPU nondeterminism over 583 steps.
- IFEval instruction-level: 62.73 → 64.87.
- GSM8K (1,319): 89.38 → 88.76. MMLU (1,003-question fixed subset): 61.85 → 61.95. Both within seed noise.

## How to reproduce

```bash
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml --seed=42
```

One H200, 45 minutes. It reads the published dataset `duythduong/ccopd-ministral3-3b-train` and writes the adapter
to the recipe's `output_dir`. Score a model with `python projects/cc_opd/eval_cc_opd.py --adapter_path <adapter>
--seed <s>`; drop `--adapter_path` for the base. The dataset itself is rebuilt by `prepare_offline_grpo_data.py`
(about 70 minutes on an H200, with the 14B teacher).

## What it builds on

- CC-OPD (Zheng et al., EMNLP 2026), https://aclanthology.org/2026.emnlp-main.1037/: the leave-one-constraint-out
  teacher signal.
- allenai/IF_multi_constraints_upto5: training prompts. google/IFEval: evaluation.

## Limits

- Offline and single round: rollouts are sampled once from the base model, not refreshed as the policy changes.
- The gain varies between training runs (+1.5 to +2.8 over two runs).
- Constraints on length (word and sentence counts) and keyword frequency got worse. Rollouts cut at the token cap
  were dropped, which biases training toward short answers.
- About 400 of the 1,354 training prompts are synthetic and built from 8 base queries.
- The IFEval scorer is our own reimplementation; 18 of its 834 instruction instances are unsupported and count as
  passed for both models.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ThanhHungtaptanhhocpython, 2026-12-07
<!-- TODO(Duy): add your own line after reading the Competition Terms yourself: "- Rules read and accepted by: @dtduy77, <date>" -->
