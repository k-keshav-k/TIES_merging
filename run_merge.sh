#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1090
source "$PROJECT_ROOT/env.sh"

OUTPUT_DIR="${MERGE_OUTPUT_DIR:-/scratch/kk6081/ties_merge/outputs/merged_model}"
mkdir -p "$OUTPUT_DIR"

echo "Starting TIES Merge..."
echo "Output: $OUTPUT_DIR"
echo "Note: Models will download into $HF_HOME"

CUDA_FLAG=""
# Only use CUDA if the GPU is new enough (PyTorch wheels typically support sm_70+).
if command -v nvidia-smi >/dev/null 2>&1; then
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ')" || CC=""
  if [[ -n "$CC" ]]; then
    MAJOR="${CC%%.*}"
    if [[ "$MAJOR" =~ ^[0-9]+$ ]] && (( MAJOR >= 7 )); then
      CUDA_FLAG="--cuda"
    else
      echo "Detected GPU compute capability $CC (< 7.0): forcing CPU merge (no --cuda)."
    fi
  fi
fi

mergekit-yaml "$PROJECT_ROOT/config.yaml" "$OUTPUT_DIR" --allow-crimes ${CUDA_FLAG}

echo "Merge Complete! Model saved to $OUTPUT_DIR"