#!/usr/bin/env bash
# Install the General Pickup grasp worker. Run from a Python 3.11 environment.
set -euo pipefail
unset PYTHONPATH

setup_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(dirname -- "$setup_dir")
source_dir="$project/5_references/GraspGenX"
worker="$source_dir/.venv/bin/python"
source_revision=16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
mode=${1:-install}
case "$mode" in
    install) bootstrap=${GRASPGENX_PYTHON:-python} ;;
    --check) bootstrap="$worker" ;;
    *) echo "Usage: bash setup/setup_graspgenx.sh [--check]" >&2; exit 2 ;;
esac

"$bootstrap" -c 'import platform, sys; sys.exit(0 if (sys.version_info[:2], platform.system(), platform.machine()) == ((3, 11), "Linux", "x86_64") else "GraspGenX requires Linux x86_64 and Python 3.11 for this dependency lock.")'

if [[ "$mode" == install && ! -e "$source_dir" ]]; then
    mkdir -p -- "$project/5_references"
    staging=$(mktemp -d "$project/5_references/.graspgenx.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    curl -fL --retry 3 --connect-timeout 15 \
        "https://codeload.github.com/NVlabs/GraspGenX/tar.gz/$source_revision" -o "$staging/source.tar.gz"
    tar -xzf "$staging/source.tar.gz" -C "$staging"
    mv -T -- "$staging/GraspGenX-$source_revision" "$source_dir"
fi

# Works with the pinned GitHub archive and with a git checkout. Detect local
# source changes before installing an editable package over an existing worker.
"$bootstrap" - "$source_dir" <<'PY'
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
digest = hashlib.sha256()
for path in [*sorted((root / "graspgenx").rglob("*.py")), root / "pyproject.toml"]:
    digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
if digest.hexdigest() != "94f03c5ae69a685570f091a7578f5dacaa568845204974d0ab1f3ebfec66b4fb":
    sys.exit(f"GraspGenX source at {root} differs from the pinned NVlabs revision.")
PY

export GRASPGENX_CHECKPOINT_DIR="$project/1_models/GraspGenX"
export GRASPGENX_GRIPPER_CFG_DIR="$source_dir/ext/gripper_descriptions"

if [[ "$mode" == install ]]; then
    if [[ ! -x "$worker" ]]; then
        "$bootstrap" -m venv "$source_dir/.venv"
    fi
    "$worker" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else "Existing GraspGenX worker requires Python 3.11.")'
    if ! "$worker" -m pip --version >/dev/null 2>&1; then
        "$worker" -m ensurepip
    fi
    "$worker" -m pip install -r "$setup_dir/graspgenx-linux-x86_64.txt" -e "$source_dir"
    "$worker" - <<'PY'
from huggingface_hub import snapshot_download
import os

snapshot_download("adithyamurali/GraspGenXModel", revision="7c834043c11a11417e31d6d5ea9355801e40a2c1",
                  allow_patterns="release/**", local_dir=os.environ["GRASPGENX_CHECKPOINT_DIR"])
snapshot_download("adithyamurali/gripper_descriptions", repo_type="dataset",
                  revision="19a03c00d19aeaf052d0f6801f0041982d676e8a",
                  allow_patterns="gripper_descriptions/assets/x_grippers/arx_x5/**",
                  local_dir=os.environ["GRASPGENX_GRIPPER_CFG_DIR"])
PY
fi

(
    cd -- "$GRASPGENX_CHECKPOINT_DIR"
    sha256sum --check <<'SHA256'
16aedbdc23441a1db818261b865f55bd71451d6224fc514615e0d1ab744b7dcb  release/gen/config.yaml
8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44  release/gen/epoch_736.pth
43cf8ea0ade67d938040bde0df318b3f4c9c19e4f88d97052dc175df2c28c8e7  release/dis/config.yaml
cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e  release/dis/epoch_1056.pth
SHA256
)
"$worker" - "$setup_dir/graspgenx-linux-x86_64.txt" <<'PY'
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import sys

requirements = Path(sys.argv[1]).read_text().splitlines()
for line in requirements:
    if "==" in line:
        name, expected = line.split("==", 1)
        actual = version(name)
        if actual != expected:
            sys.exit(f"{name}: expected {expected}, got {actual}")

root = Path(os.environ["GRASPGENX_GRIPPER_CFG_DIR"]) / "gripper_descriptions/assets/x_grippers/arx_x5"
digest = hashlib.sha256()
for path in sorted(p for p in root.rglob("*") if p.is_file()):
    digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
if digest.hexdigest() != "db1280de3e65674206186d3176d9da9464d76d01d38d8607bf9b7f678969d14d":
    sys.exit("The ARX X5 gripper files do not match the pinned dataset.")

import torch
from graspgenx.samplers import run_planner_on_object
from graspgenx.x_grippers import resolve_gripper_info

if torch.__version__ != "2.14.1+cu130" or torch.version.cuda != "13.0":
    sys.exit(f"Unexpected GraspGenX torch/CUDA build: {torch.__version__} / {torch.version.cuda}")
gripper = resolve_gripper_info("arx_x5")
if gripper.collision_mesh is None or not len(gripper.collision_mesh.vertices):
    sys.exit("ARX X5 collision mesh failed to load.")
print("GraspGenX runtime, checkpoints and ARX X5 assets verified.")
print("GPU available to the grasp worker:", torch.cuda.is_available())
PY
