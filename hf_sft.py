import os
from huggingface_hub import Volume, get_token, run_job

hf_token = os.environ.get("HF_TOKEN") or get_token()
if not hf_token:
    raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

job = run_job(
    image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",
    command=[
        "halo",
        "launch",
        "sft",
        "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
        "--",
        "--output_dir=/outputs/qwen3-4b-lora",
        "--push_to_hub=true",
        "--hub_model_id=my-user/qwen3-4b-ultrachat-lora",
        "--report_to=none",
    ],
    flavor="h200",
    timeout="2h",
    name="halo-sft-h200",
    env={
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/outputs/hf",
    },
    secrets={"HF_TOKEN": hf_token},
    volumes=[
        Volume(type="bucket", source="cuongquangnam/halo-runs", mount_path="/outputs"),
    ],
)

print(f"Submitted HF Job: {job.id} ({job.url})")