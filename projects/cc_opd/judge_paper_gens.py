#!/usr/bin/env python3
"""Score paper-suite generations locally (IFBench rules + concurrent Mistral judge).

Typical flow after an HF Jobs ``--mode generate`` upload:

  python projects/cc_opd/judge_paper_gens.py \\
    --gens_name paper_base_seed0.gens.json \\
    --tasks ifbench,muldimif,cfbench \\
    --output_json projects/cc_opd/results/paper_base_seed0.json \\
    --upload

Loads repo-root ``.env`` into ``os.environ`` if ``MISTRAL_API_KEY`` / ``HF_TOKEN``
are not already set (plain ``KEY=value`` lines; no need to ``source`` first).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parent.parent


def _load_dotenv(path: Path) -> None:
    """Set missing keys from a simple KEY=VALUE .env (does not override existing env)."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = val


def _ensure_ifbench_deps() -> None:
    """Install vendored IFBench verifier deps into the current interpreter if missing."""
    os.environ.setdefault("NLTK_DATA", str(Path.home() / ".cache" / "cc_opd_nltk_data"))
    Path(os.environ["NLTK_DATA"]).mkdir(parents=True, exist_ok=True)
    try:
        import langdetect  # noqa: F401,PLC0415
    except ImportError:
        deps = ["langdetect", "nltk", "immutabledict", "emoji", "syllapy>=0.8.0", "absl-py"]
        print(f"installing IFBench deps: {deps}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])
    import nltk  # noqa: PLC0415

    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.download(pkg, download_dir=os.environ["NLTK_DATA"], quiet=True)
        except Exception as exc:
            print(f"nltk download {pkg} skipped: {exc!r}", flush=True)


def main() -> None:
    _load_dotenv(REPO / ".env")
    parser = argparse.ArgumentParser(description="Local judge for paper-suite .gens.json")
    parser.add_argument("--repo", type=str, default="cuongquangnam/ccopd-ministral3-3b-paper-evals")
    parser.add_argument("--gens_name", type=str, required=True, help="Hub file, e.g. paper_base_seed0.gens.json")
    parser.add_argument("--gens_json", type=Path, default=None, help="local gens file; skips Hub download")
    parser.add_argument("--tasks", type=str, default="ifbench,muldimif,cfbench")
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--judge_workers", type=int, default=16)
    parser.add_argument("--keep_samples", action="store_true")
    parser.add_argument("--output_json", type=Path, required=True)
    parser.add_argument("--upload", action="store_true", help="upload scored JSON to --repo")
    parser.add_argument("--upload_name", type=str, default=None, help="Hub path; default strip .gens")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if "ifbench" in tasks:
        _ensure_ifbench_deps()

    if not (os.environ.get("MISTRAL_API_KEY") or "").strip():
        # IFBench-only runs still ok without a key; warn if LLM benches present
        llm = [t for t in tasks if t != "ifbench"]
        if llm:
            raise SystemExit(
                "MISTRAL_API_KEY required for LLM-judged tasks "
                "(put it in repo-root .env or export it)"
            )

    if args.gens_json:
        gens_path = args.gens_json
    else:
        gens_path = Path(
            hf_hub_download(args.repo, args.gens_name, repo_type="dataset")
        )

    cmd = [
        sys.executable,
        str(_HERE / "eval_paper_suite.py"),
        "--mode",
        "score",
        "--generations_json",
        str(gens_path),
        "--tasks",
        args.tasks,
        "--judge_workers",
        str(args.judge_workers),
        "--output_json",
        str(args.output_json),
    ]
    if args.judge_model:
        cmd += ["--judge_model", args.judge_model]
    if args.keep_samples:
        cmd.append("--keep_samples")
    print("running:", " ".join(cmd), flush=True)
    # score mode does not load the LM; eval_paper_suite still imports torch/peft —
    # run inside Halo image when host lacks them, else direct.
    rc = subprocess.run(cmd, cwd=str(REPO)).returncode
    if rc != 0:
        raise SystemExit(rc)

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token  # noqa: PLC0415

                token = get_token()
            except Exception:
                token = None
        if not token:
            raise SystemExit(
                "--upload needs HF_TOKEN in .env or an `huggingface-cli login` cache; "
                "scoring already wrote --output_json"
            )
        api = HfApi(token=token)
        upload_name = args.upload_name or args.gens_name.replace(".gens.json", ".json")
        api.upload_file(
            path_or_fileobj=str(args.output_json),
            path_in_repo=upload_name,
            repo_id=args.repo,
            repo_type="dataset",
        )
        print(f"uploaded {upload_name} -> {args.repo}", flush=True)


if __name__ == "__main__":
    main()
