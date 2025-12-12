#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH_ROOT="/scratch/kk6081/ties_merge"

# mergekit requires Python >= 3.10
PYTHON_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$cand"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: No python3 found in PATH."
  exit 1
fi

PY_VER="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_OK="$($PYTHON_BIN -c 'import sys; print(int(sys.version_info >= (3,10)))')"
if [[ "$PY_OK" != "1" ]]; then
  echo "ERROR: mergekit requires Python >= 3.10, but $PYTHON_BIN is $PY_VER."
  echo "Fix: load a newer Python module (e.g. module load python/3.10) or install python3.10+, then re-run."
  exit 1
fi

VENV_DIR="$SCRATCH_ROOT/venv"
# If a venv already exists but was created with an older Python, recreate it.
if [[ -x "$VENV_DIR/bin/python" ]]; then
  VENV_PY_OK="$("$VENV_DIR/bin/python" -c 'import sys; print(int(sys.version_info >= (3,10)))')" || VENV_PY_OK="0"
  if [[ "$VENV_PY_OK" != "1" ]]; then
    echo "Found existing venv with Python < 3.10 at $VENV_DIR; recreating it."
    rm -rf "$VENV_DIR"
  fi
fi

CACHE_DIR="$SCRATCH_ROOT/cache"
HF_HOME="$CACHE_DIR/huggingface"
# TRANSFORMERS_CACHE is deprecated in Transformers v5; HF_HOME covers it.
TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
HF_DATASETS_CACHE="$CACHE_DIR/datasets"
TORCH_HOME="$CACHE_DIR/torch"
OUTPUT_DIR="$SCRATCH_ROOT/outputs"

mkdir -p "$SCRATCH_ROOT" "$CACHE_DIR" "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$OUTPUT_DIR"

echo "[1/4] Creating venv at: $VENV_DIR (python: $PYTHON_BIN $PY_VER)"
if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

# Force caches to /scratch (keeps home directory clean)
# TRANSFORMERS_CACHE is deprecated in Transformers v5; HF_HOME covers it.
export HF_HOME HF_DATASETS_CACHE TORCH_HOME
# Optional but nice for large model downloads
export HF_HUB_ENABLE_HF_TRANSFER=1
# Avoid tokenizer fork warnings in some environments
export TOKENIZERS_PARALLELISM=false

echo "[2/4] Upgrading base tooling"
python -m pip install -q --upgrade pip wheel setuptools

echo "[3/4] Installing dependencies"
# Pinned-ish versions for stability; adjust if your cluster has constraints.
python -m pip install -q \
  "torch" \
  "transformers>=4.45" \
  "accelerate>=0.34" \
  "datasets>=2.20" \
  "evaluate>=0.4" \
  "bitsandbytes" \
  "sentencepiece" \
  "protobuf" \
  "safetensors" \
  "tqdm" \
  "pyyaml" \
  "huggingface_hub>=0.24"

# Install mergekit (main tool for model merging)
python -m pip install -q "git+https://github.com/arcee-ai/mergekit.git"

echo "[4/4] Writing env helper: $PROJECT_ROOT/env.sh"
cat > "$PROJECT_ROOT/env.sh" <<'EOF'
# Source this before running merge/eval:
#   source ./env.sh

export SCRATCH_ROOT="/scratch/kk6081/ties_merge"
export VENV_DIR="$SCRATCH_ROOT/venv"

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

export CACHE_DIR="$SCRATCH_ROOT/cache"
export HF_HOME="$CACHE_DIR/huggingface"
# TRANSFORMERS_CACHE is deprecated in Transformers v5; HF_HOME covers it.
# export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export TORCH_HOME="$CACHE_DIR/torch"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

export MERGE_OUTPUT_DIR="$SCRATCH_ROOT/outputs/merged_model"
EOF

echo "Setup complete."
echo "Next: source ./env.sh"