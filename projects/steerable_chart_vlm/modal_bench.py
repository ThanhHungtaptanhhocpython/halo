"""Run baseline deceptive-chart evaluation across candidate VLMs on Modal (using Halo's public Hopper image)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "halo-chart-baseline-bench"
REPO_ROOT = Path(__file__).resolve().parents[2]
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
    .add_local_dir(str(PROJECT_DIR), remote_path="/workspace/projects/steerable_chart_vlm")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

CANDIDATE_MODELS = (
    ("ft-hf", "Qwen/Qwen3.5-9B"),
    ("ft-mistral", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
    ("ft-gemma", "google/gemma-3-12b-it"),
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def eval_one_model(track: str, model_id: str, num_samples: int = 100, seed: int = 202612) -> dict:
    import subprocess
    import sys

    for sub in ("hf", "hf/datasets", "tmp", "bench_outputs"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    safe_name = model_id.replace("/", "__")
    out_json = Path(f"/mnt/halo/bench_outputs/{safe_name}_seed{seed}.json")
    preds_jsonl = Path(f"/mnt/halo/bench_outputs/{safe_name}_seed{seed}_preds.jsonl")
    fresh_dir = Path(f"/mnt/halo/bench_outputs/eval_charts_seed{seed}")

    cmd = [
        sys.executable,
        "/workspace/projects/steerable_chart_vlm/eval_chart.py",
        "--model_name_or_path",
        model_id,
        "--fresh_dir",
        str(fresh_dir),
        "--num_samples",
        str(num_samples),
        "--seed",
        str(seed),
        "--output_json",
        str(out_json),
        "--predictions_jsonl",
        str(preds_jsonl),
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_chart.py failed for {model_id} with exit code {proc.returncode}")

    result = json.loads(out_json.read_text(encoding="utf-8"))
    result["track"] = track
    volume.commit()
    return result


@app.local_entrypoint()
def main(num_samples: int = 100, seed: int = 202612, only_track: str = "") -> None:
    targets = [(t, m) for t, m in CANDIDATE_MODELS if not only_track or t == only_track]
    results = list(eval_one_model.starmap([(t, m, num_samples, seed) for t, m in targets]))

    print("\n=== BASELINE BENCHMARK SUMMARY ===")
    for r in sorted(results, key=lambda x: x["accuracy"]):
        print(
            f"{r['track']:10s} | {r['model']:45s} | acc={r['accuracy']:5.2f}% | "
            f"avg_tok={r['avg_tokens']:6.1f} | per_trap={r['per_trap_accuracy']}"
        )

    out_path = PROJECT_DIR / f"baseline_bench_seed{seed}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full summary -> {out_path}")
