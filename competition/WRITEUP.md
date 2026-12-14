# Offline CC-OPD at data scale for Ministral-3-3B

Team lead: @ThanhHungtaptanhhocpython  
Track: ft-mistral · Halo Competition (White Circle)  
Model: mistralai/Ministral-3-3B-Instruct-2512-BF16  
Hardware: 1× H200 on HuggingFace Jobs with the Halo hopper image

## Background: the CC-OPD paper

**CC-OPD** (Counterfactual Constraint-Conditioned On-Policy Distillation; Zheng et al., EMNLP 2026, [anthology](https://aclanthology.org/2026.emnlp-main.1037/)) targets multi-constraint instruction following: one prompt carries several verifiable rules, and a response should satisfy all of them. A single scalar reward often credits a near-miss the same as a full miss. CC-OPD instead uses a teacher to force-score each on-policy student response under the full constraint set and under leave-one-out prompts that drop one constraint at a time. If the teacher's likelihood of the response falls when a constraint is removed, that constraint actually shaped the text; the clipped log-prob shift becomes per-constraint credit. Combined with a distillation term toward the teacher, that signal drives an **online** RL loop (full fine-tune, many GPUs, refreshed rollouts) in the paper.

## What we did and why

Small instruct models often meet most constraints in such a prompt and miss one; IFEval's prompt-level strict score then fails the whole prompt. We ask whether an **offline**, one-GPU take on CC-OPD still moves a 3B model.

We post-trained Ministral-3-3B with Halo's offline GRPO trainer and LoRA. Rewards follow the paper's counterfactual idea, plus programmatic verifiers. The goal was a clear IFEval strict gain on one H200 without changing Halo's package code. Training and eval live under `projects/cc_opd/` on branch `duy/ft-mistral`.

## Method

1. Prompts. The scale dataset comes from `allenai/IF_multi_constraints_upto5` (about 4k IF-style prompts after filtering) plus a small synthetic set from our constraint builders. Prompts that match IFEval eval items are removed.
2. Rollouts. The frozen 3B samples eight completions per prompt. Completions that hit the length cap before EOS are dropped so the trainer does not learn a mid-sentence stop.
3. Rewards. Defined in the next subsection. Scale knobs: `λ = 2`, `c = 5`, `constraint_weight = 4`, `distill_weight = 1`, teacher Ministral-3-14B.
4. Training. Halo `scripts/training/grpo/offline.py` with recipe `projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml`: LoRA r16/α32 on language-model attention and MLP projections, DAPO loss, z-normalized advantages, `kl_beta: 0.05` toward the frozen 3B base, two epochs on the published Hub dataset (~3332 prompt groups). Seed 42.

This differs from the CC-OPD paper's online multi-GPU loop: rollouts are sampled once from the base, we train LoRA instead of full weights, and we add an explicit verifier term. The paper's token-level `-KL` credit is split here into a sequence-level distill term in the stored reward and `kl_beta` toward the frozen 3B base in the trainer.

### Reward function

For one completion `y` under constraint set `C = {c_1, …, c_m}`, the teacher is force-scored on the full prompt and on each leave-one-out prompt `C \ {c_i}`. Let `ℓ_t(C)` be the teacher's log-prob of token `t` of `y` under the full set, and `ℓ_t(C \ {c_i})` under leave-one-out `i`. Implemented as `completion_reward` plus the distill add-on in `projects/cc_opd/prepare_offline_grpo_data.py`; shift math in `projects/cc_opd/scoring.py`.

Per token, the raw counterfactual shift sums over constraints:

\[
\delta_t = \sum_{i=1}^{m} \bigl(\ell_t(C) - \ell_t(C \setminus \{c_i\})\bigr)
\]

Symmetric clip, then mean over the completion's `T` tokens:

\[
\hat{\delta}_t = \mathrm{clip}(\delta_t, -c, +c), \qquad
r_{\mathrm{cf}} = \lambda \cdot \frac{1}{T}\sum_{t=1}^{T} \hat{\delta}_t
\]

Verifier bonus: fraction of constraints that pass pure-Python checkers on `y`:

\[
r_{\mathrm{ver}} = w_{\mathrm{ver}} \cdot \frac{\#\{c \in C : c(y)\}}{|C|}
\]

Distill term: mean per-token teacher−student log-ratio on the full prompt, the sequence form of the paper's `-KL` credit:

\[
r_{\mathrm{dist}} = \frac{1}{T}\sum_{t=1}^{T}\bigl(\ell_t^{\mathrm{teacher}}(C) - \ell_t^{\mathrm{student}}(C)\bigr)
\]

Scalar reward stored on the offline GRPO row:

\[
r(y) = r_{\mathrm{cf}} + r_{\mathrm{ver}} + w_{\mathrm{dist}} \cdot r_{\mathrm{dist}}
\]

Scale-run values: `λ = 2`, `c = 5`, `w_ver = 4`, `w_dist = 1`. A positive `δ_t` means the teacher assigns higher probability to token `t` when the missing constraint is present, so that constraint is credited. The trainer then forms z-normalized advantages over the eight completions and applies DAPO with `kl_beta = 0.05` toward the frozen base.

Submitted artifacts:

- Adapter: `cuongquangnam/ccopd-ministral3-3b-scale-adapter`
- Train data: `cuongquangnam/ccopd-ministral3-3b-scale-data`
- Eval dumps: `cuongquangnam/ccopd-ministral3-3b-scale-evals`

## Results

Headline eval uses `projects/cc_opd/eval_cc_opd.py` at temperature 0.6, top-p 1.0, max 1,024 new tokens, seeds 0/1/2, one H200.

| Metric | Base | Scale adapter | Δ |
|---|---:|---:|---:|
| IFEval prompt-level strict (541) | 51.76 ± 1.16 | 58.29 ± 1.06 | +6.53 |
| IFEval instruction-level | 62.73 | 68.01 | +5.28 |
| MMLU (1,003-question fixed subset) | 61.85 | 61.02 | −0.83 |

Per-seed IFEval strict, base then scale: 52.68 → 58.41, 50.46 → 59.52, 52.13 → 56.93.

Paper-suite benches, seed 0 only. IFBench uses rules; MulDimIF and CFBench use a Mistral LLM judge, not the paper's GPT judges.

| Bench | Base | Scale |
|---|---:|---:|
| IFBench prompt strict | 18.67 | 18.67 |
| MulDimIF instruction accuracy | 27.75 | 28.0 |
| CFBench instruction accuracy | 19.0 | 15.6 |

MMLU is roughly flat. CFBench is below base under our judge.

## How to reproduce

```bash
# Train (1× H200). Reads the published Hub dataset; override epochs as in the scale job.
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py \
  projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml \
  --seed=42 --report_to=none --num_train_epochs=2 --warmup_steps=20

# Eval one seed (omit --adapter_path for the base).
python projects/cc_opd/eval_cc_opd.py \
  --model_name_or_path mistralai/Ministral-3-3B-Instruct-2512-BF16 \
  --adapter_path cuongquangnam/ccopd-ministral3-3b-scale-adapter \
  --seed 0 --temperature 0.6 --top_p 1.0 --max_new_tokens 1024 \
  --output_json eval.json

# Optional: rebuild data (needs the 14B teacher on H200).
python projects/cc_opd/prepare_offline_grpo_data.py \
  --teacher_name_or_path mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --constraint_weight 4.0 --distill_weight 1.0
```

Paper-suite scoring lives in `projects/cc_opd/eval_paper_suite.py`. Use `judge_paper_gens.py` to score HF Jobs generations locally.

Public fork branch: `duy/ft-mistral`.

## Third-party models and datasets

- mistralai/Ministral-3-3B-Instruct-2512-BF16: student and base
- mistralai/Ministral-3-14B-Instruct-2512-BF16: teacher for rewards
- allenai/IF_multi_constraints_upto5: training prompts
- google/IFEval: main eval, all 541 prompts
- cais/mmlu (all, test; every 14th question): knowledge check
- IFBench, MulDimIF, CFBench: paper-suite benches under `projects/cc_opd/`
- CC-OPD, Zheng et al., EMNLP 2026: https://aclanthology.org/2026.emnlp-main.1037/
- Halo competition base commit `4a6c0a60420262c1da8de11b32277a0d1bc1581b`

## Platforms used

- HuggingFace Jobs, 1× H200, Halo hopper image: data prep, offline GRPO training, IFEval/MMLU eval, and paper-suite generation.
- HuggingFace Hub: scale dataset, LoRA adapter, and eval dumps.
- Mistral API: LLM judge for MulDimIF and CFBench in the paper suite.
- Coding agents: Claude Code (Opus) and Cursor (Composer) while building `projects/cc_opd/`.

No Modal, Baseten, Nebius, OpenRouter, Firecrawl, or Lovable partner track. `partner_tracks` is empty.

## Limits

- Offline, single-round rollouts from the base policy. No online refresh.
- CFBench is below base under our Mistral judge.
- ComplexBench, InfoBench, and FollowBench are implemented in the repo but not in the headline table.
- LLM-judged paper benches use Mistral, not the paper's GPT judges. Absolute IFBench scores stay low for both models.
- No Halo package changes. This is a recipe, data, and LoRA submission.
