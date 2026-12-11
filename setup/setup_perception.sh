#!/usr/bin/env bash
# Run after installing the RoboDojo conda environment. ROBODOJO_SIM_PYTHON can
# point to its interpreter if that environment is not currently active.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH
sim_python="${ROBODOJO_SIM_PYTHON:-python}"
perception_python="$PWD/.venv-qwen-p0/bin/python"

"$sim_python" - <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version

if sys.version_info[:2] != (3, 11):
    raise SystemExit("Activate the RoboDojo Python 3.11 environment or set ROBODOJO_SIM_PYTHON.")
for package, expected in {"torch": "2.7.0+cu128", "torchvision": "0.22.0+cu128"}.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = "missing"
    if installed != expected:
        raise SystemExit(f"The RoboDojo base environment needs {package}=={expected} (found {installed}).")
PY

if [[ ! -x "$perception_python" ]]; then
    "$sim_python" -m venv --system-site-packages "$PWD/.venv-qwen-p0"
fi
"$perception_python" - <<'PY'
import sys
from pathlib import Path
from importlib.metadata import version
if Path(sys.prefix).resolve() != Path(".venv-qwen-p0").resolve() or sys.prefix == sys.base_prefix:
    raise SystemExit("Expected a virtual environment in .venv-qwen-p0.")
if (version("torch"), version("torchvision")) != ("2.7.0+cu128", "0.22.0+cu128"):
    raise SystemExit("The perception environment must share the CUDA PyTorch build from RoboDojo.")
PY
"$perception_python" -m pip install \
    'transformers==5.3.0' 'huggingface-hub==1.33.0' 'tokenizers==0.22.2' \
    'safetensors==0.8.0' 'numpy==1.26.0' 'scipy==1.15.3' 'Pillow==11.3.0' 'jinja2==3.1.6'

"$perception_python" - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor, Sam3VideoProcessor


def matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


checksums = {}
for line in Path("setup/perception-models.sha256").read_text().splitlines():
    checksum, filename = line.split()
    checksums[Path(filename)] = checksum

models = (
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", Path("1_models/Qwen3.5-4B")),
    ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", Path("1_models/sam3")),
)
for repo, revision, destination in models:
    files = {p: h for p, h in checksums.items() if p.parent == destination}
    if not files:
        raise SystemExit(f"No model manifest entries for {destination}")
    print(f"Verifying {repo} ({len(files)} files)", flush=True)
    needed = [p for p, h in files.items() if not matches(p, h)]
    if needed:
        if repo == "facebook/sam3":
            print("SAM3 requires approved model access at https://huggingface.co/facebook/sam3 "
                  "and an authenticated Hugging Face session or HF_TOKEN.", flush=True)
        snapshot_download(
            repo_id=repo, revision=revision, local_dir=destination,
            allow_patterns=[p.name for p in needed], force_download=any(p.is_file() for p in needed),
        )
        for p in needed:
            if not matches(p, files[p]):
                raise SystemExit(f"SHA-256 mismatch after download: {p}")
    config = AutoConfig.from_pretrained(destination, local_files_only=True)
    processor_class = Sam3VideoProcessor if repo == "facebook/sam3" else AutoProcessor
    processor_class.from_pretrained(destination, local_files_only=True)
    print(f"Verified {repo} @ {revision} ({config.model_type})", flush=True)
PY
