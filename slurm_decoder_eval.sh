#!/bin/bash
#SBATCH --job-name=mooc-decoder-eval
#SBATCH --output=logs/decoder_eval_%j.out
#SBATCH --error=logs/decoder_eval_%j.err
#SBATCH --partition=u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00

# ============================================================
#  MOOC Dropout — Decoder Evaluation
#  Runs eval_decoder.py on a compute node (recommended)
# ============================================================
# Usage:
#   sbatch slurm_decoder_eval.sh
#   sbatch slurm_decoder_eval.sh checkpoints/decoder/lora_adapter data/decoder_test.jsonl
#

set -euo pipefail

ADAPTER_DIR="${1:-checkpoints/decoder/lora_adapter}"
TEST_FILE="${2:-data/decoder_test.jsonl}"
shift $(( $# > 0 ? 1 : 0 )) || true
shift $(( $# > 0 ? 1 : 0 )) || true
EXTRA_ARGS=("$@")

mkdir -p logs

echo "================================================"
echo "  SLURM Job: Decoder Evaluation"
echo "  Node:      $(hostname)"
echo "  Date:      $(date)"
echo "  Job ID:    $SLURM_JOB_ID"
echo "  GPU:       ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "================================================"
echo "Adapter: $ADAPTER_DIR"
echo "Test:    $TEST_FILE"

# ── Environment setup ────────────────────────────────────────────────
module purge
module load u22/python/3.12.4 2>/dev/null || module load python/3.10 2>/dev/null || true
module load u22/cuda/11.8 2>/dev/null || module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || true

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
	exit 1
fi

source "$VENV_DIR/bin/activate"

PYTHON_BIN="$VENV_DIR/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
	PYTHON_BIN="python3"
fi

echo "Using venv:   $VENV_DIR"
echo "Python bin:   $PYTHON_BIN"
echo "Python path:  $($PYTHON_BIN -c 'import sys; print(sys.executable)')"
echo "Python ver:   $($PYTHON_BIN --version)"
echo "Torch check:  $($PYTHON_BIN -c 'import torch; print(torch.__version__)' 2>/dev/null || echo MISSING)"

echo ""
echo "GPU Info:"
nvidia-smi
echo ""

if [ ! -d "$(dirname "$ADAPTER_DIR")" ]; then
	echo "ERROR: checkpoints directory missing: $(dirname "$ADAPTER_DIR")"
	exit 1
fi
if [ ! -d "$ADAPTER_DIR" ]; then
	echo "ERROR: adapter_dir not found: $ADAPTER_DIR"
	exit 1
fi
if [ ! -f "$TEST_FILE" ]; then
	echo "ERROR: test_file not found: $TEST_FILE"
	exit 1
fi

echo "Starting decoder evaluation at $(date)"
"$PYTHON_BIN" eval_decoder.py --adapter_dir "$ADAPTER_DIR" --test_file "$TEST_FILE" "${EXTRA_ARGS[@]}"
echo "Decoder evaluation complete at $(date)"

