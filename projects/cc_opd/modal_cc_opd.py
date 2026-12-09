"""Modal launcher for Self-CC-OPD / CC-OPD multi-constraint training inside Halo's Hopper image."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "halo-cc-opd-prototype"
PROJECT_DIR = Path(__file__).resolve().parent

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
    .add_local_dir(str(PROJECT_DIR), remote_path="/workspace/projects/cc_opd")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


# GPU type is read on the local machine at import time; set CC_OPD_GPU="" (or "none") for a CPU-only run.
_GPU = os.environ.get("CC_OPD_GPU", "H100") or None


@app.function(
    image=image,
    gpu=_GPU,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_self_cc_opd(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    max_steps: int = 60,
    num_train: int = 128,
    num_eval: int = 40,
    seed: int = 42,
    max_new_tokens: int = 192,
) -> dict:
    import subprocess
    import sys

    for sub in ("hf", "hf/datasets", "tmp", "cc_opd_out"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    out_dir = Path(f"/mnt/halo/cc_opd_out/{model_id.replace('/', '__')}_seed{seed}")
    cmd = [
        sys.executable,
        "/workspace/projects/cc_opd/train_cc_opd.py",
        "--model_name_or_path",
        model_id,
        "--output_dir",
        str(out_dir),
        "--max_steps",
        str(max_steps),
        "--num_train",
        str(num_train),
        "--num_eval",
        str(num_eval),
        "--seed",
        str(seed),
        "--max_new_tokens",
        str(max_new_tokens),
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"train_cc_opd.py failed with exit code {proc.returncode}")

    summary = json.loads((out_dir / "cc_opd_summary.json").read_text(encoding="utf-8"))
    volume.commit()
    return summary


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
