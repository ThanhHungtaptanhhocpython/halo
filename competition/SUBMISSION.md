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
reward model. `projects/cc_opd/prepare_offline_grpo_data.py` rolls group completions from the frozen
base model and forced-scores each one under the full constraint set and under every leave-one-out
prompt, so the reward is the clipped CC-OPD counterfactual shift (`scoring.py`, Eq. 2-7) plus
programmatic verifiers for the 25 google/IFEval instruction types and the synthetic constraint kinds in
`constraints.py`. Training data mixes real multi-constraint prompts from
`allenai/IF_multi_constraints_upto5` with synthetic ones, after removing every prompt that overlaps
`google/IFEval` exactly or by 5-gram containment. The trainer is Halo's unmodified
`scripts/training/grpo/offline.py`; the only changes to the recipe are a LoRA adapter (r=16), prompt
and completion limits wide enough to keep the prompt the rollouts actually saw (1024/768), and a small
KL anchor (`kl_beta` 0.05) so the policy is not pinned to the base.

## Result

Headline metric: google/IFEval prompt-strict accuracy, base model vs our adapter, on H200, greedy
decoding, three seeds. The numbers go into `result.baseline` / `result.value` in `submission.yaml` from
the final H200 run; this page states no number the manifest does not hold. Secondary metric: the 40
synthetic multi-constraint items from `constraints.py` (seed 9999), instruction accuracy and
constraint satisfaction.

## How to reproduce

```bash
# run.command, from a clean checkout on the public Halo 1.3.0 image, no token
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  projects/cc_opd/cc_opd_offline_grpo_submit.yaml \
  --model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  --output_dir=/tmp/cc_opd_out/qwen3-4b-submit --seed=42 --report_to=none

# finetune.eval_command, one model per run
python projects/cc_opd/eval_cc_opd.py \
  --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
  --adapter_path ThanhHung2234/ccopd-qwen3-4b-h200-adapter \
  --ifeval_json projects/cc_opd/data/ifeval_eval.json \
  --fresh_eval projects/cc_opd/data/fresh_eval.json \
  --max_new_tokens 768 --seed 42 --output_json /tmp/cc_opd_eval.json
```

One H200, one GPU. `run.command` trains from the frozen file `projects/cc_opd/data/train.jsonl`
(the same rows are published as the training dataset); the data-generation step is GPU work and is
described by `finetune.dataset_code`, not part of the judged command.

## What it builds on

- CC-OPD: the counterfactual preference-distillation objective and its clipped aggregate, implemented
  in `projects/cc_opd/scoring.py` (Eq. 2-7).
- Commit `5543120a` by @dtduy77 on this repo: the tokenizer double-BOS fix, dropping cut-off rollouts,
  and the corrected IFEval verifier kwargs.
- `allenai/IF_multi_constraints_upto5` (prompts) and `google/IFEval` (eval only, never trained on).

## Limits

Only instruction-following constraints are rewarded, so knowledge, math and tool use are not improved
beyond what the KL anchor preserves; the general-capability spot check is small. Verifiers are
heuristic, so a response can pass while reading badly. Two of the 25 IFEval instruction types are
unsupported and scored neutrally. The dataset is small (about 700 prompts from two sources).

## Acknowledgment

- Rules read and accepted by: @ThanhHungtaptanhhocpython, 2026-12-07
