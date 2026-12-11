"""Eval-only HF Jobs driver: score several adapters on the same prompts with the same decoder.

No training and no prep: the frozen eval files come from the data repo, the adapters come from their
model repos, and every target is decoded with the same ``--batch_size`` (the canonical protocol the
judges rerun). Results land in ``report.json`` on the first model repo, plus one json per target.

Environment:
  HF_TOKEN                required (reads the private data repo, uploads the report)
  CC_OPD_DATA_REPO        dataset repo holding fresh_eval.json / ifeval_eval.json
  CC_OPD_MODEL            base model id                     (default Qwen/Qwen3-4B-Instruct-2507)
  CC_OPD_REPORT_REPO      model repo that receives report.json
  CC_OPD_EVAL_TARGETS     comma list of ``label=adapter_repo`` (empty adapter = base), in run order,
                          e.g. "base=,epochs3=ThanhHung2234/ccopd-qwen3-4b-3ep-h200"
  CC_OPD_EVAL_BATCH_SIZE  decode batch size                 (default 16)
  CC_OPD_EVAL_MAX_NEW_TOKENS                                (default 768)
  CC_OPD_SEED                                               (default 42)
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = Path(__file__).resolve().parent.parent.parent
DATA = Path("/tmp/cc_opd_data")
REPORT = Path("/tmp/cc_opd_eval_report.json")

MODEL = os.environ.get("CC_OPD_MODEL") or "Qwen/Qwen3-4B-Instruct-2507"
DATA_REPO = os.environ["CC_OPD_DATA_REPO"]
REPORT_REPO = os.environ["CC_OPD_REPORT_REPO"]
BATCH_SIZE = os.environ.get("CC_OPD_EVAL_BATCH_SIZE") or "16"
MAX_NEW_TOKENS = os.environ.get("CC_OPD_EVAL_MAX_NEW_TOKENS") or "768"
SEED = os.environ.get("CC_OPD_SEED") or "42"

api = HfApi(token=os.environ["HF_TOKEN"])


def _targets() -> list[tuple[str, str]]:
    raw = os.environ.get("CC_OPD_EVAL_TARGETS") or "base="
    out: list[tuple[str, str]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        label, _, adapter = item.partition("=")
        out.append((label.strip(), adapter.strip()))
    return out


def _publish(report: dict) -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        api.upload_file(path_or_fileobj=str(REPORT), path_in_repo="eval_report.json", repo_id=REPORT_REPO)
    except Exception as exc:  # never kill a paid run over the report
        print(f"report upload failed: {exc!r}", flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("fresh_eval.json", "ifeval_eval.json"):
        hf_hub_download(repo_id=DATA_REPO, repo_type="dataset", filename=name, local_dir=str(DATA))
        print(f"downloaded {name}", flush=True)

    report: dict = {"model": MODEL, "batch_size": int(BATCH_SIZE), "max_new_tokens": int(MAX_NEW_TOKENS),
                    "seed": int(SEED), "targets": [], "started_unix": time.time()}
    for label, adapter in _targets():
        out_path = DATA / f"eval_{label}.json"
        cmd = [
            sys.executable, "projects/cc_opd/eval_cc_opd.py",
            "--model_name_or_path", MODEL,
            "--fresh_eval", str(DATA / "fresh_eval.json"),
            "--ifeval_json", str(DATA / "ifeval_eval.json"),
            "--max_new_tokens", MAX_NEW_TOKENS, "--batch_size", BATCH_SIZE, "--seed", SEED,
            "--output_json", str(out_path),
        ]
        if adapter:
            cmd += ["--adapter_path", adapter]
        print(f"=== EVAL {label}: {shlex.join(cmd)}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=str(REPO))
        seconds = round(time.time() - t0, 1)
        metrics = {}
        if out_path.exists():
            metrics = json.loads(out_path.read_text(encoding="utf-8"))
            metrics.get("ifeval", {}).pop("per_type", None)  # keep the report readable
            try:
                api.upload_file(
                    path_or_fileobj=str(out_path), path_in_repo=f"eval_{label}_bs{BATCH_SIZE}.json",
                    repo_id=DATA_REPO, repo_type="dataset",
                )
            except Exception as exc:
                print(f"upload of eval_{label}.json failed: {exc!r}", flush=True)
        report["targets"].append({"label": label, "adapter": adapter, "returncode": rc,
                                  "seconds": seconds, "metrics": metrics})
        _publish(report)
        print(f"=== EVAL {label} rc={rc} in {seconds}s", flush=True)
        if rc != 0:
            raise SystemExit(f"eval target {label} failed with exit code {rc}")

    # compact before/after table, same decoder for every row
    print("\n=== SUMMARY (batch %s, max_new_tokens %s, seed %s)" % (BATCH_SIZE, MAX_NEW_TOKENS, SEED), flush=True)
    for t in report["targets"]:
        m = t["metrics"]
        fresh = m.get("fresh_eval") or {}
        ifeval = m.get("ifeval") or {}
        print(
            f"{t['label']:>10s} | {t['seconds']:>7.0f}s | IFEval strict {ifeval.get('prompt_strict_accuracy')} "
            f"instr {ifeval.get('instruction_accuracy')} | fresh instr {fresh.get('instruction_accuracy')} "
            f"cons {fresh.get('constraint_satisfaction')}",
            flush=True,
        )
    report["done"] = True
    _publish(report)
    print("=== EVAL SWEEP DONE ===", flush=True)


if __name__ == "__main__":
    main()
