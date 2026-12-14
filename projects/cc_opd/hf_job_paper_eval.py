"""HF Jobs: run eval_paper_suite for base and/or adapter; upload JSON to a Hub dataset.

Env:
  CC_OPD_EVAL_REPO (required)
  CC_OPD_EVAL_NAME (file prefix stem, e.g. paper → paper_base_seed0.json)
  CC_OPD_MODEL, CC_OPD_ADAPTER (Hub id when evaluating the adapter)
  CC_OPD_EVAL_TARGETS  comma list: base, adapter, or both (default: adapter if CC_OPD_ADAPTER set else base)
  CC_OPD_PAPER_TASKS, CC_OPD_SEEDS, CC_OPD_EVAL_ARGS
  CC_OPD_PAPER_MODE  full | generate | score (default full). ``generate`` needs no MISTRAL_API_KEY.
  MISTRAL_API_KEY (required for full/score LLM-judged benches)
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path("/tmp/cc_opd_paper_eval")


def _install_ifbench_deps() -> None:
    """Vendored IFBench verifiers need these packages (not in the Halo image by default)."""
    os.environ.setdefault("NLTK_DATA", "/tmp/cc_opd_nltk_data")
    Path(os.environ["NLTK_DATA"]).mkdir(parents=True, exist_ok=True)
    deps = ["langdetect", "nltk", "immutabledict", "emoji", "syllapy>=0.8.0", "absl-py"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])
    import nltk  # noqa: PLC0415

    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.download(pkg, download_dir=os.environ["NLTK_DATA"], quiet=True)
        except Exception as exc:
            print(f"nltk download {pkg} skipped: {exc!r}", flush=True)


def _targets() -> list[tuple[str, str | None]]:
    """Return (label, adapter_or_none) pairs to evaluate."""
    adapter = (os.environ.get("CC_OPD_ADAPTER") or "").strip()
    raw = (os.environ.get("CC_OPD_EVAL_TARGETS") or "").strip().lower()
    if not raw:
        raw = "adapter" if adapter else "base"
    out: list[tuple[str, str | None]] = []
    for part in raw.split(","):
        t = part.strip()
        if t in ("base", "student", "none"):
            out.append(("base", None))
        elif t in ("adapter", "scale", "lora"):
            if not adapter:
                raise SystemExit("CC_OPD_EVAL_TARGETS includes adapter but CC_OPD_ADAPTER is empty")
            out.append(("scale" if t == "scale" else "adapter", adapter))
        elif t:
            raise SystemExit(f"unknown CC_OPD_EVAL_TARGETS entry {t!r}; use base and/or adapter")
    seen: set[str] = set()
    uniq: list[tuple[str, str | None]] = []
    for label, path in out:
        key = label if path is None else f"adapter:{path}"
        if key in seen:
            continue
        seen.add(key)
        uniq.append((label, path))
    return uniq


def main() -> None:
    mode = (os.environ.get("CC_OPD_PAPER_MODE") or "full").strip().lower()
    if mode not in ("full", "generate", "score"):
        raise SystemExit(f"CC_OPD_PAPER_MODE must be full|generate|score, got {mode!r}")
    tasks = os.environ.get("CC_OPD_PAPER_TASKS") or (
        "ifbench,muldimif,cfbench,complexbench,infobench,followbench"
    )
    # Scoring IFBench (and full/score modes) needs langdetect/nltk. Generate only loads JSONL.
    if mode != "generate":
        _install_ifbench_deps()
    api = HfApi(token=os.environ["HF_TOKEN"])
    eval_repo = os.environ["CC_OPD_EVAL_REPO"]
    name = os.environ.get("CC_OPD_EVAL_NAME") or "paper"
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    model = os.environ.get("CC_OPD_MODEL") or "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    OUT.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for label, adapter in _targets():
        for seed in (os.environ.get("CC_OPD_SEEDS") or "0").split(","):
            seed = seed.strip()
            if not seed:
                continue
            suffix = ".gens.json" if mode == "generate" else ".json"
            out = OUT / f"{name}_{label}_seed{seed}{suffix}"
            cmd = [
                sys.executable,
                "projects/cc_opd/eval_paper_suite.py",
                "--mode",
                mode,
                "--model_name_or_path",
                model,
                "--tasks",
                tasks,
                "--seed",
                seed,
                "--output_json",
                str(out),
            ]
            if adapter:
                cmd += ["--adapter_path", adapter]
            if mode == "score":
                gens_name = f"{name}_{label}_seed{seed}.gens.json"
                gens_path = hf_hub_download(
                    eval_repo, gens_name, repo_type="dataset", local_dir=str(OUT)
                )
                cmd += ["--generations_json", gens_path]
            cmd += shlex.split(os.environ.get("CC_OPD_EVAL_ARGS", ""))
            print(f"=== PAPER EVAL {mode} {label} seed {seed}: {shlex.join(cmd)}", flush=True)
            if subprocess.run(cmd, cwd=str(REPO)).returncode != 0:
                failed.append(f"{label}:{seed}")
                continue
            api.upload_file(
                path_or_fileobj=str(out), path_in_repo=out.name, repo_id=eval_repo, repo_type="dataset"
            )
            print(f"uploaded {out.name} -> {eval_repo}", flush=True)
    if failed:
        raise SystemExit(f"failed runs {failed}")
    print("=== PAPER EVAL DONE ===", flush=True)


if __name__ == "__main__":
    main()
