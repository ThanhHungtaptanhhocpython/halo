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
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent  # Space workdir /app holds the repo
DATA = Path(os.environ.get("CC_OPD_DATA_DIR", "/tmp/cc_opd_data"))
OUT = Path(os.environ.get("CC_OPD_OUT_DIR", "/tmp/cc_opd_out/qwen3-4b-ccopd"))
MODEL = os.environ.get("CC_OPD_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
REPORT = Path("/tmp/cc_opd_report.json")


def _load_report() -> dict:
    if REPORT.exists():
        try:
            return json.loads(REPORT.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"stages": []}


def _save_report(report: dict) -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_stage(name: str, cmd: list[str]) -> None:
    print(f"=== STAGE {name}: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    entry = {
        "stage": name,
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "stdout_tail": proc.stdout[-6000:],
        "stderr_tail": proc.stderr[-6000:],
    }
    report = _load_report()
    report.setdefault("stages", []).append(entry)
    report["updated_unix"] = time.time()
    _save_report(report)
    print(f"=== STAGE {name} rc={proc.returncode} in {entry['seconds']}s", flush=True)
    if proc.returncode != 0:
        report["failed_stage"] = name
        _save_report(report)
        raise RuntimeError(f"stage {name} failed with exit code {proc.returncode}")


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
            "--num_if_prompts", "1200",
            "--num_synthetic_prompts", "400",
            "--num_fresh_eval", "40",
            "--group_size", "8",
            "--max_new_tokens", "192",
            "--seed", "42",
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
    for fname in ("eval_base.json", "eval_adapter.json"):
        path = DATA / fname
        if path.exists():
            report[fname] = json.loads(path.read_text(encoding="utf-8"))
    report["done"] = True
    _save_report(report)
    print("=== ALL STAGES DONE ===", flush=True)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = REPORT.read_bytes() if REPORT.exists() else b'{"status": "starting"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    threading.Thread(target=pipeline, daemon=True).start()
    HTTPServer(("0.0.0.0", 7860), _Handler).serve_forever()
