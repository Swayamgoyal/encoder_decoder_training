#!/bin/bash
#SBATCH --job-name=irel-jupyterlab
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=16G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/jupyter_%j.log
#SBATCH --error=logs/jupyter_%j.err

set -euo pipefail

mkdir -p logs

echo "==============================================="
echo "  Job ID:     ${SLURM_JOB_ID:-unknown}"
echo "  Node:       $(hostname)"
echo "  Start time: $(date)"
echo "==============================================="
echo ""

# --- Load modules (best-effort; module names differ across clusters) ---
module purge || true
module load python/3.10 2>/dev/null || module load python/3.11 || true
module load cuda/12.1 2>/dev/null || module load cuda/11.8 || true

# --- Activate your project environment ---
# This venv is created by setup_env.sh
source "$HOME/mooc-env/bin/activate"

# Ensure JupyterLab is available (install once into the venv)
python -m pip show jupyterlab >/dev/null 2>&1 || python -m pip install --upgrade jupyterlab

# --- Project directory ---
cd "$HOME/irel_finetuning_hackathon"

# Avoid port conflicts
PORT=${PORT:-9090}

echo "Running JupyterLab on port ${PORT}"
echo ""
echo "To connect from your laptop, run ONE of these:"
echo ""
echo "(A) If you have ProxyJump set up in ~/.ssh/config:"
echo "    ssh -N -L ${PORT}:localhost:${PORT} -J $USER@ada.iiit.ac.in $USER@$(hostname)"
echo ""
echo "(B) Without ProxyJump (two-step tunnel):"
echo "    ssh -N -L ${PORT}:localhost:${PORT} $USER@ada.iiit.ac.in"
echo "    # then in a second terminal (from the Ada login node):"
echo "    ssh -N -L ${PORT}:localhost:${PORT} $USER@$(hostname)"
echo ""
echo "Then open in your browser: http://localhost:${PORT}"
echo ""

jupyter lab --no-browser --port="${PORT}" --ip=0.0.0.0
