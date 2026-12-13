# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @ThanhHungtaptanhhocpython
- Branch of the public fork that holds the final code: thanhhung

## What changed and why

We post-train Qwen3-4B-Instruct-2507 with Halo's offline GRPO on a counterfactual reward instead of a
reward model. `projects/cc_opd/prepare_offline_grpo_data.py` rolls group completions from the frozen base
model and forced-scores each one under the full constraint set and under every leave-one-out prompt, so
the reward is the clipped CC-OPD counterfactual shift (`scoring.py`, Eq. 2-7) plus programmatic
verifiers for the 25 google/IFEval instruction types and the synthetic constraint kinds in
`constraints.py`. Training data mixes about 500 real multi-constraint prompts from
`allenai/IF_multi_constraints_upto5` with about 200 synthetic prompts, after removing every prompt that
overlaps `google/IFEval` exactly or by 5-gram containment.

The trainer is Halo's unmodified `scripts/training/grpo/offline.py`. The recipe,
`projects/cc_opd/cc_opd_offline_grpo_submit.yaml`, trains a LoRA adapter (r=16) and keeps prompt and
completion inside the limits the rollouts saw. It also sets a small KL anchor
(`kl_beta` 0.05) so the policy is not pinned to the base model. Training runs three epochs on one H200 and
reads the frozen file `projects/cc_opd/data/train.jsonl` (571 rows), so the judged command starts at step
one without a rollout pass or a reward model. Preparing that file is the GPU step, described by
`finetune.dataset_code`; the judges do not run it.

## Result

One H200, Halo 1.3.0 hopper image, greedy decoding at `--batch_size 16`, 541 google/IFEval prompts.

| metric | base model | adapter |
|---|---|---|
| IFEval prompt-strict accuracy, mean of 3 seeds | 78.00 | 79.55 |
| IFEval prompt-strict, seeds 42 / 43 / 44 | 78.00 | 79.67 / 80.04 / 78.93 |
| IFEval instruction-level accuracy, mean of 3 seeds | 83.80 | 85.18 |
| fresh_eval instruction accuracy, mean of 3 seeds | 92.5 | 95.83 |
| fresh_eval constraint satisfaction, mean of 3 seeds | 97.71 | 98.75 |
| gsm8k, 100 questions, seed 42 | 92.0 | 91.0 |
| MMLU, 100 questions, seed 42 | 39.0 | 36.0 |

The gain is modest: 1.55 points with a seed spread of 0.57, about 2.7 seed standard deviations above the
base. All three seeds beat the base, and the weakest one (78.93) is 5 prompts ahead of it. Scoring one
adapter takes 836 to 962 s, so the eval budget is comfortable.

## How to reproduce

```bash
# run.command: 3 epochs, one GPU, no token, logging off
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  projects/cc_opd/cc_opd_offline_grpo_submit.yaml \
  --model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  --output_dir=/tmp/cc_opd_out/qwen3-4b-submit --seed=42 --num_train_epochs=3.0 --report_to=none

# finetune.eval_command: drop --adapter_path to score the base model instead
python projects/cc_opd/eval_cc_opd.py \
  --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
  --adapter_path ThanhHung2234/ccopd-qwen3-4b-3ep-h200 \
  --ifeval_json projects/cc_opd/data/ifeval_eval.json \
  --fresh_eval projects/cc_opd/data/fresh_eval.json \
  --max_new_tokens 768 --batch_size 16 --seed 42 --output_json /tmp/cc_opd_eval.json
```

Seeds 43 and 44 ran the same command with `--seed=43` and `--seed=44`. The whole rerun needs no HF token
and uploads nothing.

## Third-party material

- `Qwen/Qwen3-4B-Instruct-2507`, the base model and the Self-CC-OPD teacher. No revision was pinned; it was
  resolved from the Hub default branch when the data was built on 2026-12-11.
- `allenai/IF_multi_constraints_upto5`, the source of the real training prompts. No revision pin.
- `google/IFEval`, the eval set, used for scoring only and never for training. No revision pin.
- `openai/gsm8k` and `cais/mmlu`, the general-capability spot check, scored on the first 100 items each.
- CC-OPD, the counterfactual preference-distillation objective that `scoring.py` implements.
- Commit `5543120a` by @dtduy77 on this repo: the tokenizer double-BOS fix, the drop of cut-off rollouts, and
  the IFEval verifier kwargs.
- Halo 1.3.0, from `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

Only instruction-following style constraints are rewarded, so knowledge, math and tool use are not
improved beyond what the KL anchor keeps. The general-capability spot check is 100 items per set, enough
to notice a large drop and not a 3-point one, so we claim nothing either way. Verifiers are heuristic
(regex, word counts, Unicode script names), so a response can pass while reading badly.

One instruction type has no full check: `language:response_language` falls back to a 14-entry script map,
which covers 13 of its 31 instances in this set. The other 18, Latin-script and unmapped scripts among
them, are scored as satisfied rather than verified, and that lifts the base and the adapter alike.

Two types get slightly worse on every seed: `keywords:letter_frequency` 69.7 to 63.6 and
`change_case:capital_word_frequency` 90.0 to 85.0, on 33 and 20 prompts. `punctuation:no_comma` drops 1.6
points. The training set is small, 571 rows from about 700 prompts and two sources, so the gain may not
transfer to other instruction styles.

## Platforms used

- HuggingFace Jobs: three train-and-eval runs, one H200 each, at seeds 42, 43 and 44, one eval-only
  sweep, the general-capability check and a baseline sweep. Every number here comes from these runs.
- HuggingFace Spaces: one earlier one-epoch trial on an A100 GPU Space. No number in this submission comes
  from it.
- Modal: `projects/cc_opd/modal_cc_opd.py` is the early launcher and stays in the tree. No number here
  comes from a Modal run.
- Brev: nothing in this submission ran on Brev, so it is not counted as a platform.
- Cost: no figure is recorded, so none is stated here.

## Acknowledgment

- Rules read and accepted by: @ThanhHungtaptanhhocpython, 2026-12-07
