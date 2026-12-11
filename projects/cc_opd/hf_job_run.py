"""HF Jobs driver: one CC-OPD offline trial on one GPU (prep -> eval base -> train -> eval adapter), results to the Hub.

Runs inside the public Halo image with this folder mounted at /workspace/projects/cc_opd, so the Halo 1.3.0 that the
image holds at /workspace trains. Every stage's log tail and the eval metrics go to report.json, which is uploaded to
CC_OPD_MODEL_REPO after every stage: the job's disk is deleted when it exits.

Environment (all optional except HF_TOKEN):
  CC_OPD_MODEL        student and frozen self-teacher        (default mistralai/Ministral-3-3B-Instruct-2512-BF16)
  CC_OPD_CONFIG       Halo offline-GRPO YAML                  (default projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml)
  CC_OPD_MODEL_REPO   private Hub repo for adapter + report   (required)
  CC_OPD_DATA_REPO    private Hub dataset repo for the data   (required)
  CC_OPD_NUM_IF, CC_OPD_NUM_SYNTHETIC, CC_OPD_NUM_FRESH, CC_OPD_GROUP_SIZE, CC_OPD_MAX_NEW_TOKENS (rollouts),
  CC_OPD_EVAL_MAX_NEW_TOKENS (eval, default 1024), CC_OPD_GEN_BATCH_PROMPTS (prompts per rollout batch), CC_OPD_SEED
  CC_OPD_TEACHER (default: the student), CC_OPD_CONSTRAINT_WEIGHT, CC_OPD_DISTILL_WEIGHT
  CC_OPD_IFEVAL_LIMIT first N IFEval items to score (0 = all 541); CC_OPD_MAX_STEPS caps training (0 = full epoch)
  CC_OPD_EXTRA_TRAIN_ARGS  extra --key=value overrides for the trainer, space separated
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parent.parent.parent
DATA = Path("/tmp/cc_opd_data")
OUT = Path("/tmp/cc_opd_out/run")
REPORT = Path("/tmp/cc_opd_report.json")
LOCAL_CONFIG = Path("/tmp/cc_opd_config.yaml")


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


MODEL = _env("CC_OPD_MODEL", "mistralai/Ministral-3-3B-Instruct-2512-BF16")
CONFIG = _env("CC_OPD_CONFIG", "projects/cc_opd/cc_opd_offline_grpo_ministral3.yaml")
MODEL_REPO = os.environ["CC_OPD_MODEL_REPO"]
DATA_REPO = os.environ["CC_OPD_DATA_REPO"]
MAX_NEW_TOKENS = _env("CC_OPD_MAX_NEW_TOKENS", "192")
EVAL_MAX_NEW_TOKENS = _env("CC_OPD_EVAL_MAX_NEW_TOKENS", "1024")
SEED = _env("CC_OPD_SEED", "42")

api = HfApi(token=os.environ["HF_TOKEN"])
report: dict = {"model": MODEL, "config": CONFIG, "stages": [], "started_unix": time.time()}


def _publish_report() -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        api.upload_file(path_or_fileobj=str(REPORT), path_in_repo="report.json", repo_id=MODEL_REPO)
    except Exception as exc:  # a failed upload must not kill a paid run; the next stage retries it
        print(f"report upload failed: {exc!r}", flush=True)


def _run_stage(name: str, cmd: list[str]) -> None:
    print(f"=== STAGE {name}: {shlex.join(cmd)}", flush=True)
    t0 = time.time()
    tail: deque[str] = deque(maxlen=200)
    with subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            tail.append(line)
    report["stages"].append(
        {"stage": name, "returncode": proc.returncode, "seconds": round(time.time() - t0, 1),
         "log_tail": "".join(tail)[-8000:]}
    )
    _publish_report()
    print(f"=== STAGE {name} rc={proc.returncode} in {report['stages'][-1]['seconds']}s", flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"stage {name} failed with exit code {proc.returncode}")


def _upload_folder(folder: Path, repo_id: str, repo_type: str = "model") -> None:
    """Upload a folder; a failed upload is logged, never fatal: the run's other artifacts still go up."""
    try:
        api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=str(folder))
    except Exception as exc:
        print(f"upload of {folder} failed: {exc!r}", flush=True)


def _upload_adapter() -> None:
    checkpoints = sorted(OUT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    _upload_folder(checkpoints[-1] if checkpoints else OUT, MODEL_REPO)


def _write_local_config() -> str:
    """The recipe trains on the published dataset; this run trains on the train.jsonl its own prep just wrote."""
    lines = (REPO / CONFIG).read_text(encoding="utf-8").splitlines()
    start = lines.index("dataset:")
    end = start + 1
    while end < len(lines) and lines[end].startswith("- "):
        end += 1
    lines[start + 1 : end] = [f"- {DATA / 'train.jsonl'}"]
    LOCAL_CONFIG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(LOCAL_CONFIG)


def _limit_ifeval(limit: int) -> None:
    path = DATA / "ifeval_eval.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["items"] = payload["items"][:limit]
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _eval_metrics(name: str) -> dict:
    path = DATA / name
    if not path.exists():
        return {}
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics.get("ifeval", {}).pop("samples", None)
    return metrics


def main() -> None:
    api.create_repo(MODEL_REPO, private=True, exist_ok=True)
    api.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
    py = sys.executable

    _run_stage("prep", [
        py, "projects/cc_opd/prepare_offline_grpo_data.py",
        "--model_name_or_path", MODEL, "--output_dir", str(DATA),
        "--num_if_prompts", _env("CC_OPD_NUM_IF", "1200"),
        "--num_synthetic_prompts", _env("CC_OPD_NUM_SYNTHETIC", "400"),
        "--num_fresh_eval", _env("CC_OPD_NUM_FRESH", "40"),
        "--group_size", _env("CC_OPD_GROUP_SIZE", "8"),
        "--max_new_tokens", MAX_NEW_TOKENS, "--seed", SEED,
        "--gen_batch_prompts", _env("CC_OPD_GEN_BATCH_PROMPTS", "32"),
        "--teacher_name_or_path", _env("CC_OPD_TEACHER", MODEL),
        "--constraint_weight", _env("CC_OPD_CONSTRAINT_WEIGHT", "1.0"),
        "--distill_weight", _env("CC_OPD_DISTILL_WEIGHT", "0.0"),
    ])
    limit = int(_env("CC_OPD_IFEVAL_LIMIT", "0"))
    if limit:
        _limit_ifeval(limit)
    _upload_folder(DATA, DATA_REPO, "dataset")

    eval_cmd = [
        py, "projects/cc_opd/eval_cc_opd.py", "--model_name_or_path", MODEL,
        "--tasks", "ifeval,fresh", "--temperature", "0",
        "--fresh_eval", str(DATA / "fresh_eval.json"), "--ifeval_json", str(DATA / "ifeval_eval.json"),
        "--max_new_tokens", EVAL_MAX_NEW_TOKENS,
    ]
    _run_stage("eval_base", eval_cmd + ["--output_json", str(DATA / "eval_base.json")])
    report["eval_base"] = _eval_metrics("eval_base.json")

    train_cmd = [
        "torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py", _write_local_config(),
        f"--model_name_or_path={MODEL}", f"--output_dir={OUT}", f"--seed={SEED}",
    ]
    max_steps = int(_env("CC_OPD_MAX_STEPS", "0"))
    if max_steps:
        train_cmd.append(f"--max_steps={max_steps}")
    train_cmd += shlex.split(_env("CC_OPD_EXTRA_TRAIN_ARGS", ""))
    _run_stage("train", train_cmd)
    _upload_adapter()

    _run_stage("eval_adapter", eval_cmd + ["--adapter_path", str(OUT), "--output_json", str(DATA / "eval_adapter.json")])
    report["eval_adapter"] = _eval_metrics("eval_adapter.json")

    _upload_folder(DATA, DATA_REPO, "dataset")
    report["done"] = True
    _publish_report()
    print("=== ALL STAGES DONE ===", flush=True)


if __name__ == "__main__":
    main()
