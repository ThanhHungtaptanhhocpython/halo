"""Baseline sweep: how low do candidate models score on our IFEval/fresh_eval ruler, token-free?

One HF Jobs run, no prep and no training. For each candidate it first checks that the model can be
downloaded WITHOUT a token (the judges rerun in a sandbox with no token, so a gated model is useless
for us), then scores google/IFEval (541 prompts) and fresh_eval (40 prompts) with the same decoder the
submission uses (``--batch_size 16``, greedy). Results go to ``baseline_models.json`` in the data repo
after every model, so a late failure still leaves the earlier numbers on the Hub.

Environment:
  HF_TOKEN             required only to upload the reports (the probes and downloads run tokenless)
  CC_OPD_DATA_REPO     dataset repo with ifeval_eval.json / fresh_eval.json + the report destination
  CC_OPD_BASELINE_BATCH_SIZE   decode batch size (default 16)
  CC_OPD_BASELINE_MAX_NEW_TOKENS (default 768)
  CC_OPD_BASELINE_SEED (default 42)
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

REPO = Path(__file__).resolve().parent.parent.parent
DATA = Path("/tmp/cc_opd_data")
REPORT = Path("/tmp/cc_opd_baseline_report.json")

DATA_REPO = os.environ["CC_OPD_DATA_REPO"]
BATCH_SIZE = os.environ.get("CC_OPD_BASELINE_BATCH_SIZE") or "16"
MAX_NEW_TOKENS = os.environ.get("CC_OPD_BASELINE_MAX_NEW_TOKENS") or "768"
SEED = os.environ.get("CC_OPD_BASELINE_SEED") or "42"

# (model id, track, enable_thinking: -1 template default, 0 off, 1 on)
CANDIDATES: list[tuple[str, str, int]] = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "ft-hf", -1),
    ("Qwen/Qwen2.5-3B-Instruct", "ft-hf", -1),
    ("Qwen/Qwen3-1.7B", "ft-hf", 0),          # template turns reasoning on by default: score with it off
    ("google/gemma-3-4b-it", "ft-gemma", -1),
    ("openai/gpt-oss-20b", "ft-gpt-oss", -1),
]

api = HfApi(token=os.environ["HF_TOKEN"])


def _slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", model).strip("-").lower()


def _tokenless_probe(model: str) -> tuple[bool, str]:
    """Can a sandbox with no token fetch this repo at all?"""
    try:
        hf_hub_download(repo_id=model, filename="config.json", token=False)
        return True, "ok"
    except GatedRepoError as exc:
        return False, f"gated: {str(exc).splitlines()[0][:160]}"
    except HfHubHTTPError as exc:
        return False, f"http {getattr(exc.response, 'status_code', '?')}: {str(exc)[:120]}"
    except Exception as exc:  # noqa: BLE001 - any failure means the judges cannot load it either
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def _publish(report: dict) -> None:
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        api.upload_file(path_or_fileobj=str(REPORT), path_in_repo="baseline_models.json",
                        repo_id=DATA_REPO, repo_type="dataset")
    except Exception as exc:
        print(f"report upload failed: {exc!r}", flush=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("fresh_eval.json", "ifeval_eval.json"):
        hf_hub_download(repo_id=DATA_REPO, repo_type="dataset", filename=name, local_dir=str(DATA))
    report: dict = {"batch_size": int(BATCH_SIZE), "max_new_tokens": int(MAX_NEW_TOKENS),
                    "seed": int(SEED), "results": [], "started_unix": time.time()}

    for model, track, thinking in CANDIDATES:
        entry = {"model": model, "track": track, "enable_thinking": thinking}
        ok, why = _tokenless_probe(model)
        entry["tokenless_download"] = ok
        entry["tokenless_note"] = why
        print(f"=== PROBE {model}: {'OK' if ok else 'FAIL'} ({why})", flush=True)
        if not ok:
            report["results"].append(entry)
            _publish(report)
            continue

        out_path = DATA / f"baseline_{_slug(model)}.json"
        cmd = [
            sys.executable, "projects/cc_opd/eval_cc_opd.py",
            "--model_name_or_path", model,
            "--fresh_eval", str(DATA / "fresh_eval.json"),
            "--ifeval_json", str(DATA / "ifeval_eval.json"),
            "--max_new_tokens", MAX_NEW_TOKENS, "--batch_size", BATCH_SIZE, "--seed", SEED,
            "--enable_thinking", str(thinking),
            "--output_json", str(out_path),
        ]
        print(f"=== EVAL {model}: {shlex.join(cmd)}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=str(REPO))
        entry["returncode"] = rc
        entry["seconds"] = round(time.time() - t0, 1)
        if out_path.exists():
            metrics = json.loads(out_path.read_text(encoding="utf-8"))
            metrics.get("ifeval", {}).pop("per_type", None)
            entry["metrics"] = metrics
            try:
                api.upload_file(path_or_fileobj=str(out_path), path_in_repo=f"baseline_{_slug(model)}.json",
                                repo_id=DATA_REPO, repo_type="dataset")
            except Exception as exc:
                print(f"upload of {out_path.name} failed: {exc!r}", flush=True)
        report["results"].append(entry)
        _publish(report)
        print(f"=== EVAL {model} rc={rc} in {entry['seconds']}s", flush=True)

    print("\n=== BASELINE SUMMARY (batch %s, greedy, seed %s)" % (BATCH_SIZE, SEED), flush=True)
    for r in report["results"]:
        m = r.get("metrics") or {}
        i = m.get("ifeval") or {}
        f = m.get("fresh_eval") or {}
        print(
            f"{r['model']:>34s} | {r['track']:>10s} | tokenless {'OK' if r['tokenless_download'] else 'FAIL'}"
            f" | strict {i.get('prompt_strict_accuracy')} | instr {i.get('instruction_accuracy')}"
            f" | fresh {f.get('instruction_accuracy')}/{f.get('constraint_satisfaction')}"
            f" | {r.get('seconds', 0)}s",
            flush=True,
        )
    report["done"] = True
    _publish(report)
    print("=== BASELINE SWEEP DONE ===", flush=True)


if __name__ == "__main__":
    main()
