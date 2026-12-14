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

Ministral-3-3B often satisfies most constraints in a multi-constraint prompt but drops one, so IFEval's
prompt-level strict score fails the whole prompt. We post-trained it with Halo offline GRPO
(`scripts/training/grpo/offline.py`, LoRA) on a larger IF-style offline-CC-OPD dataset: a 14B teacher scores
each of eight student responses with and without each constraint, and programmatic checks add reward. Prep and
training live in `projects/cc_opd/`; no Halo package code is changed. The submitted checkpoint is the scale
adapter `cuongquangnam/ccopd-ministral3-3b-scale-adapter`.

## Result

IFEval prompt-level strict accuracy, all 541 prompts, temperature 0.6, top-p 1.0, up to 1,024 new tokens, seeds
0, 1 and 2, one H200, scored by `projects/cc_opd/eval_cc_opd.py`:

- Base 51.76 ± 1.16 → scale adapter 58.29 ± 1.06 (+6.53).
- IFEval instruction-level: 62.73 → 68.01.
- GSM8K (1,319): 89.38 → 72.76. MMLU (1,003-question fixed subset): 61.85 → 61.02.
- Paper suite, seed 0 only, Mistral judge for LLM benches: IFBench strict 18.67 → 18.67; MulDimIF 27.75 → 28.0;
  CFBench 19.0 → 15.6.

## How to reproduce

```bash
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml --seed=42 --report_to=none
```

One H200. It reads `cuongquangnam/ccopd-ministral3-3b-scale-data` (must be public for judging) and writes the
adapter. Score with `python projects/cc_opd/eval_cc_opd.py --adapter_path <adapter> --seed <s> --temperature 0.6`;
drop `--adapter_path` for the base. Rebuild data with `prepare_offline_grpo_data.py` (14B teacher on H200).

## What it builds on

- CC-OPD (Zheng et al., EMNLP 2026), https://aclanthology.org/2026.emnlp-main.1037/
- allenai/IF_multi_constraints_upto5; google/IFEval

## Limits

- Offline, single-round rollouts from the base policy.
- GSM8K regresses under the IF-focused reward; CFBench is below base under our Mistral judge.
- ComplexBench, InfoBench and FollowBench are implemented but not in the headline table.
- LLM-judged paper benches use Mistral, not the paper's GPT judges.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ThanhHungtaptanhhocpython, 2026-12-07
<!-- TODO(Duy): add your own line after reading the Competition Terms yourself: "- Rules read and accepted by: @dtduy77, <date>" -->
