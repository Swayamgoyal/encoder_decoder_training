#!/bin/bash
# ============================================================
#  Environment Setup — IIT Delhi Ada Cluster
# ============================================================
#
#  Run this ONCE on the Ada login node before submitting jobs.
#
#  Usage:
#      bash setup_env.sh
#
#  This will:
#      1. Load Python and CUDA modules
#      2. Create a virtual environment at ~/mooc-env
#      3. Install PyTorch with CUDA 12.1 support
#      4. Install all project dependencies
#
# ============================================================

set -e

echo "=============================================="
echo "  Setting up MOOC Dropout Prediction environment"
echo "  Target: Ada SLURM cluster"
echo "=============================================="
echo ""

# ── Pick a scratch location to avoid $HOME quota ─────────────────────
# Ada users typically have a small $HOME quota (~25GB). Put caches + venv
# on a larger filesystem if available.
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

# Common caches that otherwise grow under ~/.cache and ~/.cache/huggingface
export XDG_CACHE_HOME="$SCRATCH_BASE/.cache"
export HF_HOME="$SCRATCH_BASE/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$SCRATCH_BASE/.cache/torch"
export PIP_CACHE_DIR="$SCRATCH_BASE/.cache/pip"

echo "Using SCRATCH_BASE=$SCRATCH_BASE"

# ── Load modules (Ada uses Lmod) ─────────────────────────────────────
module purge || true

# Python module name varies on clusters. Try a few common ones.
PYTHON_MODULE=${PYTHON_MODULE:-u22/python/3.12.4}
if ! module load "$PYTHON_MODULE" 2>/dev/null; then
    module load u22/python/3.12.4 2>/dev/null || \
    module load python/3.10 2>/dev/null || \
    module load python/3.11 2>/dev/null || \
    module load python/3.9 2>/dev/null || \
    module load python 2>/dev/null || true
fi

PYTHON_BIN=${PYTHON_BIN:-python}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN=python3
    fi
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo ""
    echo "ERROR: Could not load a Python module via 'module load'."
    echo "Run: module avail python"
    echo "Then rerun with: PYTHON_MODULE=<exact-module-name> bash setup_env.sh"
    exit 1
fi

echo "Using PYTHON_BIN=$PYTHON_BIN"

# CUDA module is optional for PyTorch wheels (they bundle CUDA libs),
# but bitsandbytes may need system CUDA. Load what exists on your cluster.
module load u22/cuda/11.8 2>/dev/null || module load cuda/12.1 2>/dev/null || module load cuda/11.8 2>/dev/null || module load cuda/11.7 2>/dev/null || true

echo "Loaded modules:"
module list
echo ""

# ── Create virtual environment ───────────────────────────────────────
# Put the venv on scratch to avoid filling $HOME.
VENV_DIR="$SCRATCH_BASE/mooc-env"

if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists at $VENV_DIR"
    echo "To recreate, delete it first: rm -rf $VENV_DIR"
    echo ""
else
    echo "Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo "Done."
    echo ""
fi

source "$VENV_DIR/bin/activate"

# Use the venv's python explicitly from here on.
VENV_PY="$VENV_DIR/bin/python"
if [ ! -x "$VENV_PY" ]; then
    # Some environments name it python3
    VENV_PY="$VENV_DIR/bin/python3"
fi
if [ ! -x "$VENV_PY" ]; then
    echo "ERROR: Could not find python inside the virtualenv at $VENV_DIR"
    exit 1
fi

# ── Upgrade pip ──────────────────────────────────────────────────────
echo "Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

# ── Install PyTorch (choose a CUDA wheel) ───────────────────────────
# NOTE: Ada GPU nodes can have different driver versions.
# If you hit CUDA/driver errors at runtime, switch TORCH_CUDA to cu118.
TORCH_CUDA=${TORCH_CUDA:-cu121}
echo ""
echo "Installing PyTorch wheel: ${TORCH_CUDA} ..."
"$VENV_PY" -m pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"

# ── Install project dependencies ────────────────────────────────────
echo ""
echo "Installing project dependencies..."
"$VENV_PY" -m pip install -r requirements.txt

# ── bitsandbytes (may need special handling on Ada) ──────────────────
# bitsandbytes should install via requirements.txt, but if you get
# errors about missing CUDA libraries, try building from source:
#
#   pip uninstall bitsandbytes
#   git clone https://github.com/TimDettmers/bitsandbytes.git
#   cd bitsandbytes
#   CUDA_HOME=/usr/local/cuda-12.1 make cuda12x
#   python setup.py install
#   cd ..
#
# Or use the pre-built multi-backend version:
#   pip install bitsandbytes --prefer-binary

# ── Create project directories ──────────────────────────────────────
echo ""
echo "Creating project directories..."
mkdir -p data
mkdir -p processed_data
mkdir -p checkpoints/encoder
mkdir -p checkpoints/decoder
mkdir -p logs
mkdir -p results/decoder

# ── Verify installation ─────────────────────────────────────────────
echo ""
echo "Verifying installation..."
python -c "
import torch
print(f'  PyTorch:       {torch.__version__}')
print(f'  CUDA:          {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU:           {torch.cuda.get_device_name(0)}')
    print(f'  CUDA version:  {torch.version.cuda}')

import transformers
print(f'  Transformers:  {transformers.__version__}')

import peft
print(f'  PEFT:          {peft.__version__}')

import trl
print(f'  TRL:           {trl.__version__}')
"

echo ""
echo "=============================================="
echo "  ✅  Environment ready at $VENV_DIR"
echo "=============================================="
echo ""
echo "  Activate with:   source $VENV_DIR/bin/activate"
echo ""
echo "  Next steps:"
echo "    1. Run feature engineering:"
echo "       sbatch slurm_feature_eng.sh"
echo ""
echo "    2. Or run the full pipeline:"
echo "       bash slurm_full_pipeline.sh"
echo ""
echo "  ⚠️  Decoder data generation (Ollama):"
echo "    The decoder training data must be generated LOCALLY"
echo "    since Ada does not have Ollama installed."
echo "    On your local machine:"
echo "      ollama serve &"
echo "      python generate_decoder_data.py \\"
echo "          --features_csv data/features.csv \\"
echo "          --output_dir data"
echo "    Then scp the data/ directory to Ada."
echo ""
