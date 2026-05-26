#!/bin/bash
#SBATCH --job-name=mooc-preprocess
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err
#SBATCH --partition=u22              # Ada partition (per sinfo)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00              # 1 hour should be plenty
#
# ============================================================
#  MOOC Dropout — Step 1: Data Preprocessing
#  Converts XuetangX CSV → tokenised HuggingFace dataset
# ============================================================
#
#  Submit with:
#      sbatch slurm_preprocess.sh
#
# ============================================================

echo "================================================"
echo "  SLURM Job: Data Preprocessing"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "================================================"

# ── Environment setup ────────────────────────────────────────────────
# EDIT THESE to match your cluster's module system
module purge
module load u22/python/3.12.4 2>/dev/null || module load python/3.10 2>/dev/null || true  # or: module load anaconda3
# module load cuda/12.1           # Not needed for preprocessing

# Activate your virtual environment
if [ -z "${SCRATCH_BASE:-}" ]; then
    if [ -d "/ssd_scratch/$USER" ]; then
        SCRATCH_BASE="/ssd_scratch/$USER"
    elif [ -d "/home2/$USER" ]; then
        SCRATCH_BASE="/home2/$USER"
    elif [ -d "/scratch/$USER" ]; then
        SCRATCH_BASE="/scratch/$USER"
    else
        SCRATCH_BASE="$HOME"
    fi
fi
export XDG_CACHE_HOME="$SCRATCH_BASE/.cache"
export HF_HOME="$SCRATCH_BASE/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$SCRATCH_BASE/.cache/torch"
export PIP_CACHE_DIR="$SCRATCH_BASE/.cache/pip"

# Option A: venv
source "$SCRATCH_BASE/mooc-env/bin/activate"
# Option B: conda
# conda activate mooc-env

# ── Create log directory ─────────────────────────────────────────────
mkdir -p logs

# ── Run preprocessing ────────────────────────────────────────────────
python data_preprocessing.py \
    --features_csv data/features.csv \
    --label_col truth \
    --output_dir processed_data \
    --max_length 128 \
    --balance_strategy undersample

echo ""
echo "Preprocessing complete at $(date)"
