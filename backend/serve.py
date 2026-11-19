import os
from pathlib import Path
import modal

def _sanitize_requirements():
    req_path = Path(__file__).parent / "requirements.txt"
    raw = req_path.read_bytes()

    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8", errors="replace")

    text = text.replace("\x00", "")

    skip = (
        "pywin32",
        "torch==",
        "torchvision==",
        "opencv-python==",
        "numpy==",
        "pandas==",
        "scipy==",
        "pyarrow==",
    )
    skip_exact = ("opencv-python",)

    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if any(s.lower().startswith(p.lower()) for p in skip):
            continue
        pkg_name = s.split("==")[0].split(">=")[0].split("<=")[0].strip().lower()
        if pkg_name in [x.lower() for x in skip_exact]:
            continue
        lines.append(s)
    return lines

_is_in_modal = os.environ.get("MODAL_SERVER_URL") is not None

if _is_in_modal:
    _REQUIREMENTS = []
else:
    _REQUIREMENTS = _sanitize_requirements()

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libpq5",
        "libgomp1",
        "libglib2.0-0",
        "libgl1",
        "curl",
    )
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install("numpy", "pandas", "scipy", "pyarrow")
    .pip_install(*_REQUIREMENTS)
    .run_commands(
        "python -c \""
        "from transformers import AutoTokenizer; "
        "AutoTokenizer.from_pretrained('BAAI/bge-base-en-v1.5')"
        "\""
    )
    .add_local_dir(
        ".",
        remote_path="/app/backend",
        ignore=[
            "venv",
            ".venv",
            ".env",
            ".env.*",
            "__pycache__",
            "**/__pycache__",
            "*.pyc",
            "*.pyo",
            ".git",
            ".gitignore",
            "test_*.py",
            "*.log",
            "*.db",
            "*.sqlite",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        ],
    )
    .add_local_dir("../frontend", remote_path="/app/frontend")
)

app = modal.App("spotdraft-fastapi-backend", image=image)

app_secrets = modal.Secret.from_name("spotdraft-secrets")

@app.function(
    secrets=[app_secrets],
    cpu=2,
    memory=2048,
    timeout=300,
)
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/app/backend")
    from main import app as _app
    return _app
