"""Self-CC-OPD / CC-OPD training and evaluation loop for multi-constraint instruction following."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from constraints import (  # noqa: E402
    MultiConstraintExample,
    build_instruction,
    build_loo_prompts,
    generate_multi_constraint_dataset,
    verify_all_constraints,
)
from scoring import compute_cc_opd_rewards_list  # noqa: E402


def _format_chat_prompt(tokenizer, instruction: str) -> str:
    messages = [{"role": "user", "content": instruction}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _response_token_logps(
    model,
    prompt_ids: torch.Tensor,
    response_ids: torch.Tensor,
    *,
    no_grad: bool,
) -> torch.Tensor:
    """Forced-score ``response_ids`` conditioned on ``prompt_ids`` and return ``[T_resp]`` log-probs."""
    full_ids = torch.cat([prompt_ids, response_ids], dim=1)
    prompt_len = prompt_ids.shape[1]
    resp_len = response_ids.shape[1]

    ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
    with ctx:
        logits = model(input_ids=full_ids).logits
        # Next-token log-prob at position t predicts token t+1.
        resp_logits = logits[:, prompt_len - 1 : prompt_len + resp_len - 1, :]
        log_probs = F.log_softmax(resp_logits.float(), dim=-1)
        token_logps = log_probs.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
    return token_logps.squeeze(0)


@torch.no_grad()
def evaluate_model(
    model,
    tokenizer,
    examples: list[MultiConstraintExample],
    *,
    max_new_tokens: int,
    device: torch.device,
) -> dict:
    model.eval()
    inst_hits = 0
    frac_sum = 0.0
    for ex in examples:
        prompt_text = _format_chat_prompt(tokenizer, build_instruction(ex.query, ex.constraints))
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        resp_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        all_ok, frac = verify_all_constraints(resp_text, ex.constraints)
        inst_hits += int(all_ok)
        frac_sum += frac
    n = max(len(examples), 1)
    return {
        "num_examples": len(examples),
        "instruction_accuracy": round(inst_hits / n * 100.0, 2),
        "constraint_satisfaction": round(frac_sum / n * 100.0, 2),
    }


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        base_model.to(device)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_model, lora_cfg)

    external_teacher = None
    if args.teacher_model_name_or_path:
        external_teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model_name_or_path,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
        )
        if device.type != "cuda":
            external_teacher.to(device)
        external_teacher.eval()

    train_examples = generate_multi_constraint_dataset(args.num_train, seed=args.seed)
    eval_examples = generate_multi_constraint_dataset(args.num_eval, seed=args.seed + 9999)

    baseline_metrics = evaluate_model(
        student, tokenizer, eval_examples, max_new_tokens=args.max_new_tokens, device=device
    )
    print(f"BASELINE: {json.dumps(baseline_metrics)}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )

    for step in range(args.max_steps):
        ex = train_examples[step % len(train_examples)]
        full_inst, loo_insts = build_loo_prompts(ex.query, ex.constraints)
        full_prompt_text = _format_chat_prompt(tokenizer, full_inst)
        full_prompt_ids = tokenizer(full_prompt_text, return_tensors="pt")["input_ids"].to(device)

        # 1. On-policy student rollout under full constraint set C.
        student.eval()
        with torch.no_grad():
            rollout_ids = student.generate(
                input_ids=full_prompt_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                pad_token_id=tokenizer.pad_token_id,
            )
            response_ids = rollout_ids[:, full_prompt_ids.shape[1] :]
            if response_ids.shape[1] == 0:
                continue
            old_student_logps = _response_token_logps(student, full_prompt_ids, response_ids, no_grad=True)

        # 2. Frozen teacher forced-scores the exact same response y across |C| + 1 contexts.
        with torch.no_grad():
            if external_teacher is not None:
                teacher_full_logps = _response_token_logps(
                    external_teacher, full_prompt_ids, response_ids, no_grad=True
                )
                teacher_loo_logps = [
                    _response_token_logps(
                        external_teacher,
                        tokenizer(_format_chat_prompt(tokenizer, lp), return_tensors="pt")["input_ids"].to(device),
                        response_ids,
                        no_grad=True,
                    )
                    for lp in loo_insts
                ]
            else:
                # Self-CC-OPD: disable LoRA adapters to score with the frozen base initialization.
                with student.disable_adapter():
                    teacher_full_logps = _response_token_logps(
                        student, full_prompt_ids, response_ids, no_grad=True
                    )
                    teacher_loo_logps = [
                        _response_token_logps(
                            student,
                            tokenizer(_format_chat_prompt(tokenizer, lp), return_tensors="pt")["input_ids"].to(device),
                            response_ids,
                            no_grad=True,
                        )
                        for lp in loo_insts
                    ]

        # 3. Compute token-level CC-OPD rewards (Eq. 2, 4-7).
        rewards_list, kl_list, delta_list = compute_cc_opd_rewards_list(
            old_student_logps.tolist(),
            teacher_full_logps.tolist(),
            [t.tolist() for t in teacher_loo_logps],
            lam=args.lam,
            clip_c=args.clip_c,
        )
        advantages = torch.tensor(rewards_list, device=device, dtype=torch.float32)

        # 4. Ratio-clipped PPO update on student.
        student.train()
        optimizer.zero_grad()
        new_student_logps = _response_token_logps(student, full_prompt_ids, response_ids, no_grad=False)
        ratio = torch.exp(new_student_logps - old_student_logps.detach())
        clipped_ratio = torch.clamp(ratio, 1.0 - args.ppo_eps, 1.0 + args.ppo_eps)
        loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % args.log_every == 0 or (step + 1) == args.max_steps:
            mean_r = sum(rewards_list) / len(rewards_list)
            mean_kl = sum(kl_list) / len(kl_list)
            mean_d = sum(delta_list) / len(delta_list)
            print(
                f"step={step + 1}/{args.max_steps} loss={loss.item():.4f} "
                f"reward={mean_r:.4f} kl={mean_kl:.4f} delta={mean_d:.4f}",
                flush=True,
            )

    final_metrics = evaluate_model(
        student, tokenizer, eval_examples, max_new_tokens=args.max_new_tokens, device=device
    )
    print(f"FINAL: {json.dumps(final_metrics)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    summary = {"baseline": baseline_metrics, "final": final_metrics, "args": vars(args) | {"output_dir": str(args.output_dir)}}
    (args.output_dir / "cc_opd_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CC-OPD / Self-CC-OPD prototype training script.")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--teacher_model_name_or_path", type=str, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/cc_opd_out"))
    parser.add_argument("--num_train", type=int, default=128)
    parser.add_argument("--num_eval", type=int, default=40)
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--clip_c", type=float, default=5.0)
    parser.add_argument("--ppo_eps", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=5)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
