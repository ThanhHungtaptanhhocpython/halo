"""HF Space driver: run the full CC-OPD trial on one GPU Space (prep -> eval base -> train -> eval adapter).

Designed for a Docker Space built FROM the public Halo image with this repo at /app:
the Space's CMD runs this file; each stage is a subprocess of the Halo image's python,
stage logs and a machine-readable report land in /tmp/cc_opd_report.json, and the report
is served on port 7860 so the run can be polled over HTTPS while the Space is RUNNING.

Stages:
  1. prep          — projects/cc_opd/prepare_offline_grpo_data.py (mixed IF_multi_constraints +
                     synthetic prompts, IFEval-overlap filtered; exports ifeval_eval.json)
  2. eval_base     — projects/cc_opd/eval_cc_opd.py on fresh_eval.json + ifeval_eval.json, base model
  3. train         — torchrun scripts/training/grpo/offline.py with cc_opd_offline_grpo_hf.yaml
  4. eval_adapter  — same eval with the trained LoRA adapter
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent  # Space workdir /app holds the repo
DATA = Path(os.environ.get("CC_OPD_DATA_DIR", "/tmp/cc_opd_data"))
OUT = Path(os.environ.get("CC_OPD_OUT_DIR", "/tmp/cc_opd_out/qwen3-4b-ccopd"))
MODEL = os.environ.get("CC_OPD_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
# The report must live in a WRITABLE path: /app (the git checkout) is read-only in Space
# containers, so writing there crashes the pipeline with PermissionError. /tmp is writable
# but wiped on restart; persistence across restarts is handled by pushing the report to the
# Hub repos after every stage in _push_report.
REPORT = Path("/tmp/ccopd_report.json")


def _load_report() -> dict:
    if REPORT.exists():
        try:
            return json.loads(REPORT.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"stages": []}


def _save_report(report: dict) -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _push_report() -> None:
    """Upload the current report to the Hub repos after every stage, success or failure.

    Best-effort only: logging must never break the pipeline. (The Space's /app checkout is
    read-only, so the report cannot be committed to git from inside the container; /tmp is
    wiped on restart, hence the Hub upload is the persistence mechanism.)
    """
    token = os.environ.get("HF_TOKEN")
    if not token or not REPORT.exists():
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        for repo_id, repo_type in (
            ("ThanhHung2234/ccopd-hf-trial-data", "dataset"),
            ("ThanhHung2234/ccopd-qwen3-4b-a100-adapter", "model"),
        ):
            api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
            api.upload_file(
                path_or_file_obj=str(REPORT), path_in_repo="report.json", repo_id=repo_id, repo_type=repo_type
            )
    except Exception as exc:
        print(f"report hub push failed (non-fatal): {exc!r}", flush=True)


LIVE_LOG = Path("/tmp/stage_live.log")


def _run_stage(name: str, cmd: list[str]) -> None:
    """Run one stage, streaming its output live to the Space logs and /tmp/stage_live.log."""
    print(f"=== STAGE {name}: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    t0 = time.time()
    lines: deque[str] = deque(maxlen=4000)
    with LIVE_LOG.open("a", encoding="utf-8", buffering=1) as live:
        proc = subprocess.Popen(
            cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)  # visible in the Space's /logs/run stream
            live.write(line)
            lines.append(line)
        proc.wait()
    entry = {
        "stage": name,
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "stdout_tail": "".join(lines)[-6000:],
    }
    report = _load_report()
    report.setdefault("stages", []).append(entry)
    report["updated_unix"] = time.time()
    try:
        _save_report(report)
        _push_report()  # persist progress after every stage, success or failure
    except Exception as exc:  # logging must never kill a stage
        print(f"report save/push failed (non-fatal): {exc!r}", flush=True)
    print(f"=== STAGE {name} rc={proc.returncode} in {entry['seconds']}s", flush=True)
    if proc.returncode != 0:
        report["failed_stage"] = name
        try:
            _save_report(report)
            _push_report()
        except Exception:
            pass
        raise RuntimeError(f"stage {name} failed with exit code {proc.returncode}")


def _push_artifacts() -> dict:
    """Push the trained adapter and all data/eval artifacts to HF Hub (needs the HF_TOKEN secret).

    Model repo gets the newest checkpoint-* (LoRA adapter) plus the eval metrics and report;
    the dataset repo gets the full data dir (train.jsonl, fresh_eval.json, ifeval_eval.json,
    eval_base/eval_adapter.json) and the report. Repos are private until the final submission.
    """
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        return {"skipped": "HF_TOKEN secret not set on the Space"}
    api = HfApi(token=token)
    model_repo = "ThanhHung2234/ccopd-qwen3-4b-a100-adapter"
    data_repo = "ThanhHung2234/ccopd-hf-trial-data"
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    api.create_repo(data_repo, repo_type="dataset", private=True, exist_ok=True)

    checkpoints = sorted(OUT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    src = checkpoints[-1] if checkpoints else OUT
    api.upload_folder(repo_id=model_repo, repo_type="model", folder_path=str(src))
    for name in ("eval_base.json", "eval_adapter.json"):
        path = DATA / name
        if path.exists():
            api.upload_file(path_or_file_obj=str(path), path_in_repo=name, repo_id=model_repo, repo_type="model")
    if REPORT.exists():
        api.upload_file(path_or_file_obj=str(REPORT), path_in_repo="report.json", repo_id=model_repo, repo_type="model")
        api.upload_file(path_or_file_obj=str(REPORT), path_in_repo="report.json", repo_id=data_repo, repo_type="dataset")
    api.upload_folder(repo_id=data_repo, repo_type="dataset", folder_path=str(DATA))
    return {"model_repo": model_repo, "data_repo": data_repo, "checkpoint": str(src)}


def pipeline() -> None:
    report = _load_report()
    report["model"] = MODEL
    report["data_dir"] = str(DATA)
    _save_report(report)
    py = sys.executable

    _run_stage(
        "prep",
        [
            py, "projects/cc_opd/prepare_offline_grpo_data.py",
            "--model_name_or_path", MODEL,
            "--output_dir", str(DATA),
            "--num_if_prompts", "500",
            "--num_synthetic_prompts", "200",
            "--num_fresh_eval", "40",
            "--group_size", "8",
            "--max_new_tokens", "192",
            "--seed", "42",
            # Checkpoint train.jsonl to the Hub every 25 prompts and resume from it on
            # container restarts, so a Space sleep/restart no longer loses prep progress.
            "--upload_repo", "ThanhHung2234/ccopd-hf-trial-data",
            "--resume_from", "ThanhHung2234/ccopd-hf-trial-data",
            "--upload_every", "25",
        ],
    )

    eval_cmd = [
        py, "projects/cc_opd/eval_cc_opd.py",
        "--model_name_or_path", MODEL,
        "--fresh_eval", str(DATA / "fresh_eval.json"),
        "--ifeval_json", str(DATA / "ifeval_eval.json"),
        "--max_new_tokens", "192",
    ]
    _run_stage("eval_base", eval_cmd + ["--output_json", str(DATA / "eval_base.json")])

    _run_stage(
        "train",
        [
            "torchrun", "--nproc_per_node=1",
            "scripts/training/grpo/offline.py",
            "projects/cc_opd/cc_opd_offline_grpo_hf.yaml",
            f"--model_name_or_path={MODEL}",
            f"--output_dir={OUT}",
            "--seed=42",
        ],
    )

    _run_stage(
        "eval_adapter",
        eval_cmd + ["--adapter_path", str(OUT), "--output_json", str(DATA / "eval_adapter.json")],
    )

    report = _load_report()
    try:
        report["push"] = _push_artifacts()
    except Exception as exc:  # never fail the trial because the artifact push did
        report["push"] = {"error": repr(exc)}
    _save_report(report)
    for fname in ("eval_base.json", "eval_adapter.json"):
        path = DATA / fname
        if path.exists():
            report[fname] = json.loads(path.read_text(encoding="utf-8"))
    report["done"] = True
    _save_report(report)
    print("=== ALL STAGES DONE ===", flush=True)


def _live_tail(n: int = 40) -> str:
    try:
        lines = LIVE_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/live"):
            body = _live_tail(40).encode()
            ctype = "text/plain; charset=utf-8"
        else:
            try:
                report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {"status": "starting"}
            except (json.JSONDecodeError, OSError):
                report = {"status": "starting"}
            report["live_tail"] = _live_tail(40)
            body = json.dumps(report, ensure_ascii=False).encode()
            ctype = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def _pipeline_safe() -> None:
    try:
        pipeline()
    except Exception:
        import traceback

        report = _load_report()
        report["fatal"] = traceback.format_exc()[-4000:]
        try:
            _save_report(report)
            _push_report()
        except Exception:
            pass  # never double-fault while reporting a fault
        print("=== PIPELINE FATAL ===\n" + report["fatal"], flush=True)
    finally:
        # Give pollers ~30s to read the final report, then pause the Space so a finished or
        # crashed run never keeps billing while idle.
        time.sleep(30)
        token = os.environ.get("HF_TOKEN")
        if token:
            try:
                from huggingface_hub import HfApi

                HfApi(token=token).pause_space("ThanhHung2234/ccopd-hf-a100-run")
                print("=== SPACE PAUSED (billing stopped) ===", flush=True)
            except Exception as exc:
                print(f"pause_space failed (non-fatal): {exc!r}", flush=True)


if __name__ == "__main__":
    threading.Thread(target=_pipeline_safe, daemon=True).start()
    HTTPServer(("0.0.0.0", 7860), _Handler).serve_forever()
