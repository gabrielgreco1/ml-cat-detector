#!/usr/bin/env bash
set -euo pipefail

# install.sh — set up the cat-detector environment.
# Creates the directory structure, installs Python deps, and pre-caches
# the YOLO weights so the first detection run is fast and offline-capable.

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

log() { printf '{"step":"%s","status":"%s","detail":"%s"}\n' "$1" "$2" "${3:-}"; }

log setup start "project_dir=$PROJECT_DIR"

# 0. Select a compatible Python interpreter.
# ultralytics/PyTorch do not yet ship wheels for Python 3.14+, so the venv must
# be built with 3.11 or 3.12. Prefer the newest supported, then fall back.
# Override with PYTHON=/path/to/python3.12 ./install.sh
pick_python() {
  if [ -n "${PYTHON:-}" ] && command -v "$PYTHON" >/dev/null 2>&1; then
    echo "$PYTHON"; return 0
  fi
  for cand in python3.12 python3.11; do
    if command -v "$cand" >/dev/null 2>&1; then
      echo "$cand"; return 0
    fi
  done
  return 1
}

if ! PYTHON_BIN="$(pick_python)"; then
  sysver="$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo unknown)"
  log python error "no Python 3.11 or 3.12 found (system python3 is $sysver). ultralytics/PyTorch lack wheels for 3.14+ — install Python 3.11 or 3.12 (e.g. 'brew install python@3.12') and re-run, or set PYTHON=/path/to/python3.12"
  exit 1
fi
PYVER="$($PYTHON_BIN -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
log python selected "$PYTHON_BIN ($PYVER)"

# 1. Directory structure
mkdir -p inputs outputs models
log dirs ok "inputs/ outputs/ models/"

# 2. Python virtual environment (built with the selected interpreter)
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
  log venv created ".venv (python $PYVER)"
else
  existing="$(.venv/bin/python -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo unknown)"
  if [ "$existing" != "$PYVER" ]; then
    log venv mismatch "existing .venv is python $existing; recreating with $PYVER"
    rm -rf .venv
    "$PYTHON_BIN" -m venv .venv
    log venv recreated ".venv (python $PYVER)"
  else
    log venv exists ".venv (python $existing)"
  fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 3. Dependencies
python -m pip install --upgrade pip >/dev/null
if [ -f requirements.txt ]; then
  python -m pip install -r requirements.txt
  log deps ok "requirements.txt"
else
  log deps skipped "requirements.txt not found"
fi

# Read the model name from config.yaml (never hardcoded) so the user can swap
# models by editing config alone. Env override still wins for ad-hoc runs.
MODEL_WEIGHTS="${MODEL_WEIGHTS:-$(python - <<'PY'
import yaml
try:
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f) or {}
    # flat schema: top-level `model`; tolerate a nested {model: {name|weights}}.
    m = cfg.get("model", "")
    if isinstance(m, dict):
        m = m.get("name") or m.get("weights") or ""
    print(m or "")
except Exception:
    print("")
PY
)}"
if [ -z "$MODEL_WEIGHTS" ]; then
  log weights error "could not read model name from config.yaml; set MODEL_WEIGHTS env var"
  exit 1
fi
log model resolved "$MODEL_WEIGHTS"

# 4. Pre-cache YOLO weights into models/ on first run.
# Ultralytics auto-downloads weights on first use; we trigger that here and
# stage the file under models/ so detection runs are reproducible and offline.
if [ ! -f "models/${MODEL_WEIGHTS}" ]; then
  log weights downloading "$MODEL_WEIGHTS"
  python - "$MODEL_WEIGHTS" <<'PY'
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

weights = sys.argv[1]
# Instantiating with a known model name triggers the Ultralytics auto-download.
model = YOLO(weights)
src = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else Path(weights)
dst = Path("models") / weights
if src.resolve() != dst.resolve():
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
print(f'{{"step":"weights","status":"cached","detail":"{dst}"}}')
PY
else
  log weights exists "models/${MODEL_WEIGHTS}"
fi

log setup done "ready — drop files in inputs/ and run: python batch_process.py"
