#!/bin/bash
#SBATCH --job-name=mooc-encoder
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err
#SBATCH --partition=u22              # Ada partition (per sinfo)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1                 # Request 1 GPU (change to gpu:2 for multi-GPU)
#SBATCH --time=04:00:00              # 4 hours — DistilBERT trains fast
#
# ============================================================
#  MOOC Dropout — Step 2: DistilBERT Encoder Training
#  Fine-tunes DistilBertForSequenceClassification on GPU
# ============================================================
#
#  Submit with:
#      sbatch slurm_train.sh
#
#  Monitor:
#      squeue -u $USER
#      tail -f logs/train_<JOB_ID>.out
#
# ============================================================

echo "================================================"
echo "  SLURM Job: DistilBERT Encoder Training"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "  GPU:       $CUDA_VISIBLE_DEVICES"
echo "================================================"

# ── Environment setup ────────────────────────────────────────────────
module purge
module load u22/python/3.12.4 2>/dev/null || module load python/3.10 2>/dev/null || true
module load u22/cuda/11.8 2>/dev/null || module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true
# module load cudnn/8.9              # If needed separately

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

source "$SCRATCH_BASE/mooc-env/bin/activate"
# conda activate mooc-env

# ── Create log directory ─────────────────────────────────────────────
mkdir -p logs

# ── Print GPU info ───────────────────────────────────────────────────
echo ""
echo "GPU Info:"
nvidia-smi
echo ""

# ── Run training ─────────────────────────────────────────────────────
# Strategy A: Undersampled data (balanced 50/50), no class weights
python train_encoder.py \
    --data_dir processed_data \
    --output_dir checkpoints/encoder \
    --epochs 5 \
    --batch_size 32 \
    --lr 2e-5 \
    --grad_accum 1

# ──────────────────────────────────────────────────────────────────────
# Strategy B (alternative): Full data + class weights
# Uncomment below and comment out Strategy A if you used
# --balance_strategy weighted during preprocessing
# ──────────────────────────────────────────────────────────────────────
# python train_encoder.py \
#     --data_dir processed_data \
#     --output_dir checkpoints/encoder \
#     --epochs 5 \
#     --batch_size 16 \
#     --lr 2e-5 \
#     --grad_accum 2 \
#     --use_class_weights

echo ""
echo "Training complete at $(date)"

# ── Copy results to a safe location (optional) ──────────────────────
# cp -r checkpoints/encoder/best_model $HOME/saved_models/mooc-encoder/
