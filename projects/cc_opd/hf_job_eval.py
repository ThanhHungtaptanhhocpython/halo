"""HF Jobs driver: eval_cc_opd.py over several seeds for one model, results to a private Hub dataset repo.

Environment: CC_OPD_EVAL_REPO (required), CC_OPD_EVAL_NAME (file prefix, required), CC_OPD_MODEL,
CC_OPD_ADAPTER (Hub id or empty for the base), CC_OPD_SEEDS (default "0,1,2"), CC_OPD_EVAL_ARGS (extra flags).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parent.parent.parent
OUT = Path("/tmp/cc_opd_eval")


def main() -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    eval_repo, name = os.environ["CC_OPD_EVAL_REPO"], os.environ["CC_OPD_EVAL_NAME"]
    api.create_repo(eval_repo, repo_type="dataset", private=True, exist_ok=True)
    model = os.environ.get("CC_OPD_MODEL") or "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    adapter = os.environ.get("CC_OPD_ADAPTER", "")
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in (os.environ.get("CC_OPD_SEEDS") or "0,1,2").split(","):
        out = OUT / f"{name}_seed{seed}.json"
        cmd = [sys.executable, "projects/cc_opd/eval_cc_opd.py", "--model_name_or_path", model,
               "--seed", seed, "--output_json", str(out)]
        if adapter:
            cmd += ["--adapter_path", adapter]
        cmd += shlex.split(os.environ.get("CC_OPD_EVAL_ARGS", ""))
        print(f"=== EVAL seed {seed}: {shlex.join(cmd)}", flush=True)
        if subprocess.run(cmd, cwd=str(REPO)).returncode != 0:
            failed.append(seed)
            continue
        api.upload_file(path_or_fileobj=str(out), path_in_repo=out.name, repo_id=eval_repo, repo_type="dataset")
    if failed:
        raise SystemExit(f"seeds {failed} failed")
    print("=== ALL SEEDS DONE ===", flush=True)


if __name__ == "__main__":
    main()
