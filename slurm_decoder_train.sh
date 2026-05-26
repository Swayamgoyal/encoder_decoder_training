#!/bin/bash
#SBATCH --job-name=mooc-decoder
#SBATCH --output=logs/decoder_%j.out
#SBATCH --error=logs/decoder_%j.err
#SBATCH --partition=u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#
# ============================================================
#  MOOC Dropout — Decoder LoRA Training (Qwen2.5-1.5B)
#  Fine-tunes a decoder LLM with LoRA for dropout explanation
# ============================================================
#
#  PREREQUISITE:
#      The decoder training data must be generated LOCALLY using
#      Ollama BEFORE submitting this job to Ada. Ada does not
#      have Ollama installed. Run this on your local machine:
#
#          ollama serve &
#          python generate_decoder_data.py \
#              --features_csv data/features.csv \
#              --output_dir data
#
#      Then upload the generated data/ directory to Ada.
#
#  Submit with:
#      sbatch slurm_decoder_train.sh
#
#  Monitor:
#      squeue -u $USER
#      tail -f logs/decoder_<JOB_ID>.out
#
# ============================================================

echo "================================================"
echo "  SLURM Job: Decoder LoRA Training"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "  GPU:       $CUDA_VISIBLE_DEVICES"
echo "================================================"

# ── Environment setup ────────────────────────────────────────────────
module purge
module load u22/python/3.12.4 2>/dev/null || module load python/3.10 2>/dev/null || true
module load u22/cuda/11.8 2>/dev/null || module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true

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

# Locate venv reliably (it may have been created under /home2/$USER)
VENV_DIR=""
if [ -d "/home2/$USER/mooc-env" ]; then
    VENV_DIR="/home2/$USER/mooc-env"
elif [ -d "$SCRATCH_BASE/mooc-env" ]; then
    VENV_DIR="$SCRATCH_BASE/mooc-env"
elif [ -d "$HOME/mooc-env" ]; then
    VENV_DIR="$HOME/mooc-env"
fi

if [ -z "$VENV_DIR" ]; then
    echo "ERROR: Could not find virtualenv 'mooc-env'."
    echo "       Looked in: /home2/$USER/mooc-env, $SCRATCH_BASE/mooc-env, $HOME/mooc-env"
    echo "       Re-run setup_env.sh to create it (preferably under /home2)."
    exit 1
fi

source "$VENV_DIR/bin/activate"

PYTHON_BIN="$VENV_DIR/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

# ── Create directories ───────────────────────────────────────────────
mkdir -p logs
mkdir -p checkpoints/decoder

# ── Print GPU info ───────────────────────────────────────────────────
echo ""
echo "GPU Info:"
nvidia-smi
echo ""

# ── Verify decoder training data exists ──────────────────────────────
if [ ! -d "data" ]; then
    echo "ERROR: data/ directory not found!"
    echo "       Did you generate decoder data locally with Ollama?"
    echo "       Run: python generate_decoder_data.py --features_csv data/features.csv --output_dir data"
    exit 1
fi

# ── Run decoder training ─────────────────────────────────────────────
echo "Starting decoder LoRA training at $(date)"
echo ""

"$PYTHON_BIN" train_decoder.py \
    --data_dir data \
    --output_dir checkpoints/decoder \
    --model_name Qwen/Qwen2.5-1.5B-Instruct \
    --epochs 3 \
    --batch_size 4

echo ""
echo "Decoder training complete at $(date)"

# ── Copy results to a safe location (optional) ──────────────────────
# cp -r checkpoints/decoder $HOME/saved_models/mooc-decoder/
