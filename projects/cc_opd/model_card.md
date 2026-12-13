---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
language:
- en
tags:
- halo
- white-circle-halo-competition
- offline-grpo
- lora
- instruction-following
datasets:
- ThanhHung2234/ccopd-hf-trial-data
---

# ccopd-qwen3-4b-3ep-h200

A LoRA adapter for Qwen/Qwen3-4B-Instruct-2507, trained with Halo's offline GRPO on a counterfactual
reward. It is an entry in the [White Circle Halo Competition](https://whitecircle.com/halo/competition/),
track `ft-hf`.

This repository holds the last `checkpoint-*` of one three-epoch run (`seed 42`) as a PEFT adapter, so
`adapter_config.json` sits at the top level and the base model is loaded alongside it. Its `report.json`
records the training and eval stages of that job.

## Results

Measured on one H200 with the Halo 1.3.0 hopper image, greedy decoding at `--batch_size 16`, on the 541
prompts of `google/IFEval`:

| metric | base model | this adapter (seed 42) |
|---|---|---|
| IFEval prompt-strict accuracy | 78.00 | 79.67 |
| gsm8k, 100 questions | 92.0 | 91.0 |
| MMLU, 100 questions | 39.0 | 36.0 |

The competition manifest reports three-seed means instead, 78.00 to 79.55 for prompt-strict
(79.67 / 80.04 / 78.93) and 83.80 to 85.18 for instruction-level accuracy. Seeds 43 and 44 were trained
the same way with `--seed=43` and `--seed=44`. The gain is small and the seed spread is 0.57.

## How it was trained

- Trainer: Halo's `scripts/training/grpo/offline.py`, unmodified, on the recipe
  `projects/cc_opd/cc_opd_offline_grpo_submit.yaml` from the competition checkout.
- Adapter: LoRA rank 16, alpha 32, on every attention and MLP projection, three epochs, learning rate
  5e-05, KL anchor `kl_beta` 0.05 against the frozen base model.
- Reward: the clipped CC-OPD counterfactual shift (Eq. 2-7 in `projects/cc_opd/scoring.py`) plus
  programmatic verifiers for the `google/IFEval` instruction types and the synthetic constraints in
  `projects/cc_opd/constraints.py`. The rewards were written ahead of training by
  `projects/cc_opd/prepare_offline_grpo_data.py`, so the run needs no reward model and no online
  generation.
- Data: 571 rows in `ThanhHung2234/ccopd-hf-trial-data`, prompts from
  `allenai/IF_multi_constraints_upto5` and from the synthetic generator, with every prompt that
  overlaps `google/IFEval` exactly or by 5-gram containment removed.

## How to use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-4B-Instruct-2507"
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="bfloat16", device_map="cuda")
model = PeftModel.from_pretrained(model, "ThanhHung2234/ccopd-qwen3-4b-3ep-h200").merge_and_unload()
tokenizer = AutoTokenizer.from_pretrained(base)
```

To score it the way the competition does, from the competition checkout:

```bash
python projects/cc_opd/eval_cc_opd.py \
  --model_name_or_path Qwen/Qwen3-4B-Instruct-2507 \
  --adapter_path ThanhHung2234/ccopd-qwen3-4b-3ep-h200 \
  --ifeval_json projects/cc_opd/data/ifeval_eval.json \
  --fresh_eval projects/cc_opd/data/fresh_eval.json \
  --max_new_tokens 768 --batch_size 16 --seed 42 --output_json /tmp/cc_opd_eval.json
```

## Limitations

Only instruction-following style constraints are rewarded, so knowledge, math and tool use do not
improve; the gsm8k and MMLU rows above are a 100-question spot check that cannot resolve a 3-point move.
The verifiers are heuristics (regex, word counts, Unicode script names), so a response can pass while
reading badly. One instruction type, `language:response_language`, has no full check, and 18 of its 31
instances are scored as satisfied rather than verified. Two types get slightly worse on every seed:
`keywords:letter_frequency`, 69.7 to 63.6, and `change_case:capital_word_frequency`, 90.0 to 85.0.
Training data is small, so expect the gain to be specific to the instruction styles in it. The full
list is in `competition/SUBMISSION.md` of the branch.

## Licence and attribution

Licence: TODO, follow the licence declared on the base model's card before publishing.

Built on Qwen/Qwen3-4B-Instruct-2507, `allenai/IF_multi_constraints_upto5` and `google/IFEval`, and on
CC-OPD for the counterfactual objective. Team lead: @ThanhHungtaptanhhocpython.
