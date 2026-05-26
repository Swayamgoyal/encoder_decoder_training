@echo off
REM ============================================================
REM  MOOC Dropout Prediction — Local Windows Execution
REM  Runs the full pipeline locally for testing/development
REM ============================================================
REM
REM  Usage:
REM      run_local.bat
REM
REM  Prerequisites:
REM      - Python 3.10+ installed and on PATH
REM      - pip install -r requirements.txt
REM      - (For decoder data) Ollama installed and running
REM
REM ============================================================

setlocal EnableDelayedExpansion

echo ==================================================
echo   MOOC Dropout Prediction - Local Pipeline
echo   Date: %DATE% %TIME%
echo ==================================================
echo.

REM ── Create directories ─────────────────────────────────────────────
if not exist "data" mkdir data
if not exist "processed_data" mkdir processed_data
if not exist "checkpoints\encoder" mkdir "checkpoints\encoder"
if not exist "checkpoints\decoder" mkdir "checkpoints\decoder"
if not exist "logs" mkdir logs

REM ================================================================
REM  Step 1: Feature Engineering
REM ================================================================
echo.
echo [Step 1/6] Feature Engineering...
echo --------------------------------------------------

python feature_engineering.py ^
    --train_csv mooc-data-XuetangX/Train.csv ^
    --test_csv mooc-data-XuetangX/Test.csv ^
    --user_info_csv "mooc-data-XuetangX/user_info (1).csv" ^
    --output_csv data/features.csv

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Feature engineering failed! Exiting.
    exit /b 1
)
echo [OK] Feature engineering complete.

REM ================================================================
REM  Step 2: Data Preprocessing
REM ================================================================
echo.
echo [Step 2/6] Data Preprocessing...
echo --------------------------------------------------

python data_preprocessing.py ^
    --features_csv data/features.csv ^
    --label_col truth ^
    --output_dir processed_data ^
    --max_length 128 ^
    --balance_strategy undersample

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Data preprocessing failed! Exiting.
    exit /b 1
)
echo [OK] Data preprocessing complete.

REM ================================================================
REM  Step 3: Encoder Training (reduced epochs for local testing)
REM ================================================================
echo.
echo [Step 3/6] Encoder Training (local — 2 epochs)...
echo --------------------------------------------------

python train_encoder.py ^
    --data_dir processed_data ^
    --output_dir checkpoints/encoder ^
    --epochs 2 ^
    --batch_size 8 ^
    --lr 2e-5 ^
    --grad_accum 4

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Encoder training failed! Exiting.
    exit /b 1
)
echo [OK] Encoder training complete.

REM ================================================================
REM  Step 4: Decoder Data Generation (requires Ollama)
REM ================================================================
echo.
echo [Step 4/6] Decoder Data Generation...
echo --------------------------------------------------
echo.
echo NOTE: This step requires Ollama to be running locally.
echo   1. Install Ollama from https://ollama.com
echo   2. Run:  ollama serve
echo   3. Pull a model:  ollama pull llama3.2
echo   4. Then run:
echo.
echo      python generate_decoder_data.py --features_csv data/features.csv --output_dir data
echo.
echo If you have already generated decoder data, press any key to continue.
echo If not, press Ctrl+C to exit and generate data first.
echo.
pause

REM ================================================================
REM  Step 5: Decoder LoRA Training
REM ================================================================
echo.
echo [Step 5/6] Decoder LoRA Training...
echo --------------------------------------------------

python train_decoder.py ^
    --data_dir data ^
    --output_dir checkpoints/decoder ^
    --model_name Qwen/Qwen2.5-1.5B-Instruct ^
    --epochs 3 ^
    --batch_size 4

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Decoder training failed! Exiting.
    exit /b 1
)
echo [OK] Decoder training complete.

REM ================================================================
REM  Step 6: Decoder Evaluation
REM ================================================================
echo.
echo [Step 6/6] Decoder Evaluation...
echo --------------------------------------------------

python eval_decoder.py ^
    --model_dir checkpoints/decoder ^
    --data_dir data ^
    --output_dir results/decoder

if %ERRORLEVEL% neq 0 (
    echo.
    echo [WARNING] Decoder evaluation failed. Check eval_decoder.py exists.
)
echo [OK] Decoder evaluation complete.

REM ================================================================
REM  Done!
REM ================================================================
echo.
echo ==================================================
echo   Pipeline Complete!
echo   Date: %DATE% %TIME%
echo ==================================================
echo.
echo   Encoder checkpoint: checkpoints\encoder\
echo   Decoder checkpoint: checkpoints\decoder\
echo   Results:            results\decoder\
echo.

endlocal
