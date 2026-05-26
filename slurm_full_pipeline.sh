#!/bin/bash
# ============================================================
#  MOOC Dropout Prediction — Full Pipeline Orchestrator
#  Submits all SLURM jobs in the correct dependency order
# ============================================================
#
#  Usage:
#      bash slurm_full_pipeline.sh
#
#  Pipeline:
#      Step 1: Feature Engineering  (CPU)  — slurm_feature_eng.sh
#      Step 2: Data Preprocessing   (CPU)  — slurm_preprocess.sh   (depends on Step 1)
#      Step 3: Encoder Training     (GPU)  — slurm_train.sh        (depends on Step 2)
#      Step 4: Decoder Training     (GPU)  — slurm_decoder_train.sh (independent*)
#
#  *NOTE on Decoder Training:
#      The decoder training data must be generated LOCALLY using
#      Ollama BEFORE running this pipeline. Ada does not have Ollama.
#
#      On your LOCAL machine, run:
#          ollama serve &
#          python generate_decoder_data.py \
#              --features_csv data/features.csv \
#              --output_dir data
#
#      Then upload the data/ directory to Ada before submitting.
#      If decoder data is not yet ready, comment out Step 4 below.
#
# ============================================================

set -e

echo "=============================================="
echo "  MOOC Dropout — Full Pipeline Submission"
echo "  Date: $(date)"
echo "=============================================="
echo ""

# ── Create log directory ─────────────────────────────────────────────
mkdir -p logs

# ── Step 1: Feature Engineering (CPU) ────────────────────────────────
echo "Submitting Step 1: Feature Engineering..."
JOB1=$(sbatch --parsable slurm_feature_eng.sh)
echo "  Job ID: $JOB1"

# ── Step 2: Data Preprocessing (CPU) — depends on Step 1 ────────────
echo "Submitting Step 2: Data Preprocessing (after Job $JOB1)..."
JOB2=$(sbatch --parsable --dependency=afterok:$JOB1 slurm_preprocess.sh)
echo "  Job ID: $JOB2"

# ── Step 3: Encoder Training (GPU) — depends on Step 2 ──────────────
echo "Submitting Step 3: Encoder Training (after Job $JOB2)..."
JOB3=$(sbatch --parsable --dependency=afterok:$JOB2 slurm_train.sh)
echo "  Job ID: $JOB3"

JOB4=""
if [ -f "data/decoder_train.jsonl" ] && [ -f "data/decoder_val.jsonl" ]; then
	# ── Step 4: Decoder Training (GPU) — independent of encoder ─────────
	# NOTE: This can run in parallel with Step 3 since it only needs the
	#       decoder training data (generated locally with Ollama).
	echo "Submitting Step 4: Decoder Training (independent, parallel with Step 3)..."
	JOB4=$(sbatch --parsable slurm_decoder_train.sh)
	echo "  Job ID: $JOB4"
else
	echo "Skipping Step 4: Decoder Training — decoder JSONL files not found in data/"
	echo "  Expected: data/decoder_train.jsonl and data/decoder_val.jsonl"
	echo "  Generate locally (Ollama) and upload data/ to Ada if you want decoder training."
fi

echo ""
echo "=============================================="
echo "  All jobs submitted!"
echo "=============================================="
echo ""
echo "  Step 1 — Feature Eng:     $JOB1"
echo "  Step 2 — Preprocessing:   $JOB2  (after $JOB1)"
echo "  Step 3 — Encoder Train:   $JOB3  (after $JOB2)"
if [ -n "$JOB4" ]; then
	echo "  Step 4 — Decoder Train:   $JOB4  (independent)"
else
	echo "  Step 4 — Decoder Train:   (skipped)"
fi
echo ""
echo "  Monitor with:  squeue -u $USER"
if [ -n "$JOB4" ]; then
	echo "  Cancel all:    scancel $JOB1 $JOB2 $JOB3 $JOB4"
else
	echo "  Cancel:        scancel $JOB1 $JOB2 $JOB3"
fi
echo ""
