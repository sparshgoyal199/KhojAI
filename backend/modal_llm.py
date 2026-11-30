import os
import subprocess
import modal

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PORT = 8000

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("qwen3-4b-server", image=image)

@app.function(
    gpu="A10",
    scaledown_window=30,          # 30 sec idle ke baad band
    timeout=60 * 60,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
    },
    secrets=[modal.Secret.from_name("vllm-api-key")],
    max_containers=1
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=PORT, startup_timeout=10 * 60)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--served-model-name", "qwen3-4b",
        "--api-key", os.environ["VLLM_API_KEY"],
        "--max-model-len", "8192",
        "--max-num-seqs", "32",
        "--gpu-memory-utilization", "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
    ]
    subprocess.Popen(cmd)