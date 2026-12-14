"""Gradio ZeroGPU demo: Ministral-3-3B base vs offline CC-OPD LoRA on multi-constraint prompts."""

from __future__ import annotations

import spaces  # MUST precede torch / transformers

from pathlib import Path

import gradio as gr
import torch
from peft import PeftConfig, get_peft_model, set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

BASE_ID = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
ADAPTER_ID = "cuongquangnam/ccopd-ministral3-3b-scale-adapter"

_WRITEUP = """
## Halo Competition writeup (ft-mistral)

**Team lead:** @ThanhHungtaptanhhocpython  
**Model:** `mistralai/Ministral-3-3B-Instruct-2512-BF16`  
**Adapter:** `cuongquangnam/ccopd-ministral3-3b-scale-adapter`

Offline CC-OPD (counterfactual constraint rewards + verifier + distill) with Halo offline GRPO + LoRA on 1× H200.
IFEval prompt-level strict (3 seeds, T=0.6): **51.76 → 58.29**. Full write-up is in this Space's README.
"""

EXAMPLES = [
    [
        'Write a limerick about the word "limerick". Make sure it is funny and includes the words '
        '"limerick" and "funny". Do not use any commas. First repeat the request word for word without '
        "change, then give your answer."
    ],
    [
        "Write a short paragraph about coffee. Your entire response must be in English, and the last "
        'sentence must end with the exact phrase "That concludes my answer." Use at least 3 bullet '
        "points somewhere in the response."
    ],
    [
        "Explain what a prime number is in exactly 2 sentences. Wrap the whole answer in double quotes. "
        "Do not use the word prime more than twice."
    ],
]


def _load_model():
    cfg = AutoConfig.from_pretrained(BASE_ID)
    loader = (
        AutoModelForImageTextToText
        if getattr(cfg, "model_type", None) == "mistral3"
        else AutoModelForCausalLM
    )
    base = loader.from_pretrained(BASE_ID, dtype=torch.bfloat16)
    peft_cfg = PeftConfig.from_pretrained(ADAPTER_ID)
    model = get_peft_model(base, peft_cfg)
    weights = load_peft_weights(ADAPTER_ID, device="cpu")
    set_peft_model_state_dict(model, weights)
    # ZeroGPU packs on this call; do not use device_map="cuda".
    model.to("cuda")
    model.eval()
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


print("Loading Ministral-3-3B + CC-OPD LoRA (CPU then pack to ZeroGPU)…", flush=True)
MODEL, TOKENIZER = _load_model()
print("Model ready.", flush=True)


def _prompt_ids(user_text: str) -> torch.Tensor:
    messages = [{"role": "user", "content": user_text}]
    text = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return TOKENIZER(text, return_tensors="pt", add_special_tokens=False)


@spaces.GPU(duration=60)
def compare(
    prompt: str,
    temperature: float = 0.6,
    top_p: float = 1.0,
    max_new_tokens: int = 512,
    seed: int = 0,
) -> tuple[str, str]:
    """Generate the same multi-constraint prompt with the base model and the CC-OPD LoRA adapter."""
    prompt = (prompt or "").strip()
    if not prompt:
        return "(empty prompt)", "(empty prompt)"

    device = next(MODEL.parameters()).device
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    batch = _prompt_ids(prompt)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Cap length so a free ZeroGPU slot can finish both generations.
    max_new_tokens = int(min(max_new_tokens, 256))
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=float(temperature) if temperature > 0 else None,
        top_p=float(top_p) if temperature > 0 else None,
        pad_token_id=TOKENIZER.pad_token_id,
    )

    with torch.inference_mode():
        with MODEL.disable_adapter():
            base_out = MODEL.generate(**gen_kwargs)
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        adapt_out = MODEL.generate(**gen_kwargs)

    prompt_len = input_ids.shape[1]
    base_text = TOKENIZER.decode(base_out[0, prompt_len:].detach().cpu(), skip_special_tokens=True)
    adapt_text = TOKENIZER.decode(adapt_out[0, prompt_len:].detach().cpu(), skip_special_tokens=True)
    return str(base_text), str(adapt_text)


# Loaded at startup. Reward section uses HTML cards in the app (prettier than plain markdown math).
_WRITEUP_FULL = Path(__file__).with_name("writeup.md").read_text(encoding="utf-8")
_REWARD_HTML = Path(__file__).with_name("reward.html").read_text(encoding="utf-8")
_WRITEUP_BEFORE, _, _rest = _WRITEUP_FULL.partition("### Reward function")
_, _, _WRITEUP_AFTER = _rest.partition("Submitted artifacts:")
_WRITEUP_AFTER = "Submitted artifacts:" + _WRITEUP_AFTER

with gr.Blocks(title="Offline CC-OPD Ministral-3-3B") as demo:
    gr.Markdown("# Offline CC-OPD · Ministral-3-3B")
    gr.Markdown(_WRITEUP)

    with gr.Tab("Writeup"):
        gr.Markdown(
            "Competition writeup (same content as the Space README). "
            "On Gradio Spaces the repo README sits under the app iframe; use this tab to read it here."
        )
        gr.Markdown(_WRITEUP_BEFORE)
        gr.HTML(_REWARD_HTML)
        gr.Markdown(_WRITEUP_AFTER)

    with gr.Tab("Demo: base vs adapter"):
        gr.Markdown(
            "Same prompt, same seed. Left = frozen base; right = "
            f"`{ADAPTER_ID}`. Uses the paper's eval sampling defaults (T=0.6). "
            "First click after sleep may queue for a ZeroGPU slot."
        )
        prompt = gr.Textbox(label="Multi-constraint prompt", lines=6)
        with gr.Row():
            temperature = gr.Slider(0, 1.5, value=0.6, step=0.05, label="temperature")
            top_p = gr.Slider(0, 1.0, value=1.0, step=0.05, label="top_p")
            max_new_tokens = gr.Slider(32, 256, value=128, step=32, label="max_new_tokens")
            seed = gr.Number(value=0, precision=0, label="seed")
        btn = gr.Button("Generate both", variant="primary")
        with gr.Row():
            out_base = gr.Textbox(label="Base (no adapter)", lines=16)
            out_adapt = gr.Textbox(label="CC-OPD LoRA", lines=16)
        btn.click(
            compare,
            inputs=[prompt, temperature, top_p, max_new_tokens, seed],
            outputs=[out_base, out_adapt],
        )
        gr.Examples(examples=EXAMPLES, inputs=[prompt], label="Example prompts")

    with gr.Tab("Links"):
        gr.Markdown(
            f"""
- Adapter: https://huggingface.co/{ADAPTER_ID}
- Train data: https://huggingface.co/datasets/cuongquangnam/ccopd-ministral3-3b-scale-data
- Base model: https://huggingface.co/{BASE_ID}
- CC-OPD paper: https://aclanthology.org/2026.emnlp-main.1037/
- Writeup: open the **Writeup** tab above, or
  [README.md](https://huggingface.co/spaces/cuongquangnam/ccopd-ministral3-3b-demo/blob/main/README.md)
"""
        )

if __name__ == "__main__":
    demo.launch(mcp_server=True)
