#!/usr/bin/env bash
# ==============================================================================
# File: init_env.sh
# What it does:
#   1. Updates apt and installs system packages: python3-venv/python3-pip,
#      python3-dev (header files -- dlib's CMake build fails without them,
#      since it compiles a Python C extension against the interpreter that
#      will run it, not just links against an already-built wheel),
#      cmake/build-essential (also needed to compile dlib for
#      face_recognition), and ffmpeg/libimage-exiftool-perl. The latter two
#      aren't invoked by any script yet -- they're reserved for a possible
#      future ffprobe-based video-date extraction feature -- but are
#      installed up front since that's a one-time apt cost, not a Python
#      dependency.
#   2. Creates a dedicated Python virtual environment at ~/venvs/photo-organizer.
#   3. Upgrades pip and installs this toolkit's full Python dependencies
#      (requirements-core.txt + requirements-faces.txt) plus pytest, so the
#      test suite can also be run locally. Building face_recognition's dlib
#      dependency from source takes several minutes. For a minimal install
#      without face clustering, use requirements-core.txt alone.
#
# How to launch & activate it:
#   1. From an interactive Ubuntu / WSL terminal (so 'sudo apt' can prompt):
#        chmod +x /path/to/scripts_album/init_env.sh
#        /path/to/scripts_album/init_env.sh
#   2. Because a script runs in a child shell, activating inside init_env.sh
#      does not keep the venv active in your current shell. Activate it there:
#        source ~/venvs/photo-organizer/bin/activate
#   3. Verify activation:
#        echo "$VIRTUAL_ENV"
#        which python
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${HOME}/venvs/photo-organizer"

echo "=== 1. Installing system binaries (venv tools, build tools, ffmpeg/exiftool) ==="
sudo apt update
sudo apt install -y python3-venv python3-pip python3-dev ffmpeg libimage-exiftool-perl cmake build-essential

echo "=== 2. Creating virtual environment at ${VENV_DIR} ==="
mkdir -p "$(dirname "${VENV_DIR}")"
python3 -m venv "${VENV_DIR}"

echo "=== 3. Installing Python packages inside venv (dlib build may take several minutes) ==="
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python || true
pip install -r "${REPO_DIR}/requirements-core.txt" -r "${REPO_DIR}/requirements-faces.txt" pytest

echo "=== Done ==="
echo "Activate in your current shell with: source \"${VENV_DIR}/bin/activate\""
