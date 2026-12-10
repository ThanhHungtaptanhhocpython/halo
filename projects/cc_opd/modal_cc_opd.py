"""Modal launcher for CC-OPD on Halo: data prep, Halo offline-GRPO training, and evaluation.

The whole Halo checkout is mounted at /workspace so the training entry point runs Halo's own
scripts/training/grpo/offline.py (the OfflineGRPOTrainer stack) inside the public Halo image.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "halo-cc-opd-prototype"
PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    # Modal 1.7's add_local_dir takes `ignore`, not `ignore_hidden_files`: skip every dotfile
    # component (.git, .env, ...) so no history or local secrets enter the image.
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace",
        ignore=lambda path: any(part.startswith(".") for part in path.parts),
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# GPU type is read on the local machine at import time; set CC_OPD_GPU="" (or "none") for a CPU-only run.
_GPU = os.environ.get("CC_OPD_GPU", "H100") or None


DATA_DIR = Path("/mnt/halo/cc_opd_data")


def _run(cmd: list[str]) -> None:
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, check=False, cwd="/workspace")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}: {cmd[0]}")
    volume.commit()


def _makedirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "cc_opd_data", "cc_opd_out"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    volume.commit()


@app.function(image=image, gpu=_GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def run_self_cc_opd(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    max_steps: int = 60,
    num_train: int = 128,
    num_eval: int = 40,
    seed: int = 42,
    max_new_tokens: int = 192,
) -> dict:
    """Prototype standalone loop (projects/cc_opd/train_cc_opd.py), kept for reference."""
    _makedirs()
    out_dir = Path(f"/mnt/halo/cc_opd_out/{model_id.replace('/', '__')}_seed{seed}_proto")
    _run(
        [
            sys.executable,
            "/workspace/projects/cc_opd/train_cc_opd.py",
            "--model_name_or_path", model_id,
            "--output_dir", str(out_dir),
            "--max_steps", str(max_steps),
            "--num_train", str(num_train),
            "--num_eval", str(num_eval),
            "--seed", str(seed),
            "--max_new_tokens", str(max_new_tokens),
        ]
    )
    summary = json.loads((out_dir / "cc_opd_summary.json").read_text(encoding="utf-8"))
    volume.commit()
    return summary


@app.function(image=image, gpu=_GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=21600)
def prepare_data(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    num_if_prompts: int = 1200,
    num_synthetic_prompts: int = 400,
    num_fresh_eval: int = 40,
    group_size: int = 8,
    max_new_tokens: int = 192,
    seed: int = 42,
    if_source: str = "allenai/IF_multi_constraints_upto5",
    ifeval_source: str = "google/IFEval",
) -> dict:
    """Roll and score the offline-GRPO groups (counterfactual + verifier rewards) with the frozen base.

    Train prompts mix allenai/IF_multi_constraints_upto5 (2-5 constraints, 100% IFEval-overlap
    filtered) with the synthetic generator in constraints.py; google/IFEval is exported to
    ifeval_eval.json for the tokenless eval.
    """
    _makedirs()
    out_dir = DATA_DIR
    _run(
        [
            sys.executable,
            "/workspace/projects/cc_opd/prepare_offline_grpo_data.py",
            "--model_name_or_path", model_id,
            "--output_dir", str(out_dir),
            "--num_if_prompts", str(num_if_prompts),
            "--num_synthetic_prompts", str(num_synthetic_prompts),
            "--num_fresh_eval", str(num_fresh_eval),
            "--group_size", str(group_size),
            "--max_new_tokens", str(max_new_tokens),
            "--seed", str(seed),
            "--if_source", if_source,
            "--ifeval_source", ifeval_source,
        ]
    )
    summary = json.loads((out_dir / "fresh_eval.json").read_text(encoding="utf-8"))
    summary |= {"data_dir": str(out_dir)}
    volume.commit()
    return summary


@app.function(image=image, gpu=_GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=14400)
def train_offline_grpo(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    seed: int = 42,
    num_gpus: int = 1,
    config_path: str = "/workspace/projects/cc_opd/cc_opd_offline_grpo.yaml",
) -> dict:
    """Train CC-OPD through Halo's own OfflineGRPOTrainer entry point.

    The dataset path stays in the YAML: HaloArgumentParser refuses CLI overrides of container
    fields like ``dataset`` ("set it in the YAML"), so both YAMLs point at DATA_DIR/train.jsonl.
    Scalar fields (model, output_dir, seed) are passed as --key=value overrides, the only form
    the parser accepts. On a CPU-only container the entry point runs as plain python (torchrun
    would initialize an NCCL backend that no GPU serves).
    """
    _makedirs()
    data_file = DATA_DIR / "train.jsonl"
    if not data_file.exists():
        raise RuntimeError(f"no dataset at {data_file} — run prepare_data first")
    out_dir = Path(f"/mnt/halo/cc_opd_out/{model_id.replace('/', '__')}_seed{seed}_halo")
    overrides = [f"--model_name_or_path={model_id}", f"--output_dir={out_dir}", f"--seed={seed}"]
    import torch

    if torch.cuda.is_available():
        cmd = ["torchrun", f"--nproc_per_node={num_gpus}", "scripts/training/grpo/offline.py", config_path, *overrides]
    else:
        cmd = [sys.executable, "scripts/training/grpo/offline.py", config_path, *overrides]
    _run(cmd)
    volume.commit()
    return {"output_dir": str(out_dir), "command": " ".join(cmd)}


@app.function(image=image, gpu=_GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=7200)
def evaluate(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    adapter_path: str = "",
    seed: int = 42,
    max_new_tokens: int = 192,
) -> dict:
    """Score base (empty adapter_path) or the trained adapter on the fresh evaluation items.

    ``adapter_path`` may be an output_dir holding checkpoint-* subdirs; the newest checkpoint is
    resolved here inside the container, where the volume is mounted (Halo saves checkpoint-<step>
    under output_dir, there is no /final).
    """
    _makedirs()
    target = adapter_path
    if adapter_path:
        adapter_dir = Path(adapter_path)
        if adapter_dir.is_dir() and not (adapter_dir / "adapter_config.json").exists():
            checkpoints = sorted(adapter_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if not checkpoints:
                raise RuntimeError(f"{adapter_path} has no adapter_config.json and no checkpoint-* subdir")
            target = str(checkpoints[-1])
    cmd = [
        sys.executable,
        "/workspace/projects/cc_opd/eval_cc_opd.py",
        "--model_name_or_path", model_id,
        "--fresh_eval", str(DATA_DIR / "fresh_eval.json"),
        "--max_new_tokens", str(max_new_tokens),
        "--output_json", str(DATA_DIR / ("eval_adapter.json" if target else "eval_base.json")),
    ]
    if (DATA_DIR / "ifeval_eval.json").exists():
        cmd += ["--ifeval_json", str(DATA_DIR / "ifeval_eval.json")]
    if target:
        cmd += ["--adapter_path", target]
    _run(cmd)
    result = json.loads((DATA_DIR / ("eval_adapter.json" if target else "eval_base.json")).read_text(encoding="utf-8"))
    volume.commit()
    return result


@app.function(image=image, gpu=None, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=1800)
def tokenize_check(model_id: str = "Qwen/Qwen3-0.6B") -> dict:
    """CPU-only check: run Halo's own offline-GRPO tokenization over the prepared train.jsonl.

    Halo's model load places weights on a CUDA rank, so a GPU-less container cannot train; this
    validates the dataset schema end to end through tokenize_offline_splits (render_prompt_completions
    requires message lists) without loading weights.
    """
    _makedirs()
    import importlib.util
    from types import SimpleNamespace

    import datasets
    from transformers import AutoConfig, AutoTokenizer

    from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits

    # The training script renders each row's message lists to text before tokenizing; mirror that.
    spec = importlib.util.spec_from_file_location("offline_grpo_script", "/workspace/scripts/training/grpo/offline.py")
    offline_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline_script)

    args = SimpleNamespace(
        dataset_num_proc=1,
        max_prompt_length=512,
        max_completion_length=96,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        drop_degenerate_groups=False,
    )
    cfg = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    raw = datasets.load_dataset("json", data_files=str(DATA_DIR / "train.jsonl"))["train"]
    rendered = raw.map(lambda row: offline_script.render_offline_grpo_row(row, tokenizer, None, None))
    tokenized, _ = tokenize_offline_splits(rendered, None, args, tokenizer, cfg, None)
    volume.commit()
    return {
        "rows_in": len(raw),
        "rows_out": len(tokenized),
        "columns": tokenized.column_names,
        "group_sizes": sorted(set(tokenized["group_size"])),
        "advantage_range": [min(tokenized["advantage"]), max(tokenized["advantage"])],
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    max_steps: int = 60,
    num_train: int = 128,
    num_eval: int = 40,
    seed: int = 42,
    max_new_tokens: int = 192,
) -> None:
    summary = run_self_cc_opd.remote(
        model_id=model_id,
        max_steps=max_steps,
        num_train=num_train,
        num_eval=num_eval,
        seed=seed,
        max_new_tokens=max_new_tokens,
    )
    print("\n=== CC-OPD SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


@app.local_entrypoint()
def tokcheck(model_id: str = "Qwen/Qwen3-0.6B") -> None:
    result = tokenize_check.remote(model_id=model_id)
    print("\n=== CC-OPD HALO TOKENIZE CHECK ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))


@app.local_entrypoint()
def prep(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    num_if_prompts: int = 1200,
    num_synthetic_prompts: int = 400,
    num_fresh_eval: int = 40,
    group_size: int = 8,
    max_new_tokens: int = 192,
    seed: int = 42,
    if_source: str = "allenai/IF_multi_constraints_upto5",
    ifeval_source: str = "google/IFEval",
) -> None:
    summary = prepare_data.remote(
        model_id=model_id,
        num_if_prompts=num_if_prompts,
        num_synthetic_prompts=num_synthetic_prompts,
        num_fresh_eval=num_fresh_eval,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        seed=seed,
        if_source=if_source,
        ifeval_source=ifeval_source,
    )
    print("\n=== CC-OPD DATA PREP ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


@app.local_entrypoint()
def train(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    seed: int = 42,
    num_gpus: int = 1,
    config_path: str = "/workspace/projects/cc_opd/cc_opd_offline_grpo.yaml",
) -> None:
    summary = train_offline_grpo.remote(model_id=model_id, seed=seed, num_gpus=num_gpus, config_path=config_path)
    print("\n=== CC-OPD HALO TRAINING ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


@app.local_entrypoint()
def eval(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    adapter_path: str = "",
    seed: int = 42,
    max_new_tokens: int = 192,
) -> None:
    result = evaluate.remote(
        model_id=model_id, adapter_path=adapter_path, seed=seed, max_new_tokens=max_new_tokens
    )
    print("\n=== CC-OPD EVAL ===")
    print(json.dumps(result, indent=2, ensure_ascii=False))
