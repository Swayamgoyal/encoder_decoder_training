#!/bin/bash
#SBATCH --job-name=mooc-feature-eng
#SBATCH --output=logs/feature_eng_%j.out
#SBATCH --error=logs/feature_eng_%j.err
#SBATCH --partition=u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#
# ============================================================
#  MOOC Dropout — Step 0: Feature Engineering
#  Reads raw XuetangX CSVs and creates engineered feature set
# ============================================================
#
#  Submit with:
#      sbatch slurm_feature_eng.sh
#
#  The raw CSVs are large, hence 64 GB RAM allocation.
#  No GPU required — this is pure pandas/numpy work.
#
# ============================================================

echo "================================================"
echo "  SLURM Job: Feature Engineering"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "================================================"

# ── Environment setup ────────────────────────────────────────────────
module purge
module load u22/python/3.12.4 2>/dev/null || module load python/3.10 2>/dev/null || true
# No CUDA needed for feature engineering

# Activate virtual environment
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

source "$SCRATCH_BASE/mooc-env/bin/activate"

# ── Create output directories ────────────────────────────────────────
mkdir -p logs
mkdir -p data

# ── Run feature engineering ──────────────────────────────────────────
echo ""
echo "Starting feature engineering at $(date)"
echo ""

python feature_engineering.py \
    --train_csv mooc-data-XuetangX/Train.csv \
    --test_csv mooc-data-XuetangX/Test.csv \
    --user_info_csv 'mooc-data-XuetangX/user_info (1).csv' \
    --output_csv data/features.csv

echo ""
echo "Feature engineering complete at $(date)"
echo "Output written to data/features.csv"
