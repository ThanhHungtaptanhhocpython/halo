---
language:
- en
license: odc-by
tags:
- halo
- white-circle-halo-competition
- offline-grpo
- instruction-following
task_categories:
- text-generation
size_categories:
- n<1K
---

# ccopd-hf-trial-data

The frozen training file, the two eval exports and the eval reports of one entry in the
[White Circle Halo Competition](https://whitecircle.com/halo/competition/), track `ft-hf`: a LoRA adapter
for Qwen/Qwen3-4B-Instruct-2507 trained with Halo's offline GRPO.

Nothing here is generated at training time. `projects/cc_opd/prepare_offline_grpo_data.py` rolled the
group completions from the frozen base model and scored them once, and the judged training command only
reads `train.jsonl`.

## Files

| file | contents |
|---|---|
| `train.jsonl` | 571 offline-GRPO rows, one JSON object per line |
| `ifeval_eval.json` | all 541 `google/IFEval` prompts; the eval reads this export, so it needs no network |
| `fresh_eval.json` | 40 synthetic multi-constraint items, generator seed 10041 |
| `baseline_models.json` | the same ruler on candidate base models, each probed for a token-free download |
| `general_check_base.json`, `general_check_ep3.json` | the 100-question gsm8k and MMLU spot check, base and adapter |
| `baseline_<model>.json` | per-model IFEval and fresh-eval scores from the baseline sweep |

## Row format

```json
{"id": "mc_00000",
 "prompt": [{"role": "user", "content": "<prompt with its requirements>"}],
 "completions": [[{"role": "assistant", "content": "..."}], ...],
 "rewards": [2.599731539817254, 3.5715417427250817, ...]}
```

`completions` holds the sampled group for that prompt, up to 8, mean 7.67 over the file, and `rewards`
holds one float per completion, from -0.01 to 11.0 over the file. The trainer treats the reward list as
a fixed advantage source; it never calls a reward model.

## How the rows were built

- Prompts: about 500 real multi-constraint prompts from `allenai/IF_multi_constraints_upto5` and about
  200 synthetic prompts from `projects/cc_opd/constraints.py`. The prep step drops every prompt whose
  five-word-gram sets share 0.8 of the shorter side with a `google/IFEval` prompt, which is the
  containment rule in `projects/cc_opd/if_data.py`. Re-checked against the shipped files: 0 of the 571
  rows reaches that threshold, so `ifeval_eval.json` shares no prompt with `train.jsonl`.
- Teacher: the frozen `Qwen/Qwen3-4B-Instruct-2507`, which also rolls the completions.
- Reward: the clipped CC-OPD counterfactual shift (Eq. 2-7 in `projects/cc_opd/scoring.py`), computed by
  forced-scoring each completion under the full constraint set and under every leave-one-out prompt,
  plus programmatic verifiers for the `google/IFEval` instruction types and the synthetic constraints.

The code that produced every file here is in the competition checkout under `projects/cc_opd/`:
preparation, verifiers, reward and eval.

## Limits

The prompts cover instruction-following styles only, so a model trained on them gains on constraint
satisfaction and not on knowledge or math. The rewards come from heuristic verifiers, so a completion can
score while reading badly. The file is small: 571 rows from about 700 prompts and two sources.

## Licence and attribution

Source licences (verified on Hugging Face):
- `allenai/IF_multi_constraints_upto5`: `odc-by`
- `google/IFEval`: `apache-2.0`
- `openai/gsm8k`: `mit`
- `cais/mmlu`: `mit`
- `Qwen/Qwen3-4B-Instruct-2507` (used to roll and score completions): `apache-2.0`

This derived dataset is shared under `odc-by` (with `apache-2.0` / `mit` attribution for the upstream benchmarks and base model listed above).

Team lead: @ThanhHungtaptanhhocpython.
