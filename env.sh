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
