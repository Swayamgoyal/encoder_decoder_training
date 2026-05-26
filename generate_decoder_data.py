"""
generate_decoder_data.py — Synthetic Decoder Training Data Generator
=====================================================================
Generates ~500 high-quality personalized study-advice messages for
at-risk MOOC students using a local Llama 3 model via Ollama.

Pipeline:
    1. Load aggregated features CSV (output of feature_engineering.py)
    2. Sample ~500 diverse student profiles across risk categories
    3. Call Ollama API to generate personalized advice for each profile
    4. Validate, split 80/10/10, and save as JSONL

Usage:
    python generate_decoder_data.py \
        --features_csv data/features.csv \
        --output_dir data \
        --model llama3 \
        --num_samples 500 \
        --ollama_url http://localhost:11434

    # Resume after a crash:
    python generate_decoder_data.py \
        --features_csv data/features.csv \
        --resume
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library is required. Install with: pip install requests")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
MIN_RESPONSE_WORDS = 50
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # seconds
CHECKPOINT_INTERVAL = 50  # save every N samples
TEMPERATURE = 0.8

# Feature columns present in the XuetangX aggregated data
BEHAVIORAL_FEATURES = [
    "action_click_courseware",
    "action_click_forum",
    "action_play_video",
    "action_problem_check",
    "action_problem_check_correct",
    "action_problem_check_incorrect",
    "unique_session_count",
    "avg_nActions_per_session",
]

# Human-readable labels for features
FEATURE_LABELS = {
    "action_click_courseware":         "clicked on courseware",
    "action_click_forum":             "clicked on forum",
    "action_click_about":             "clicked about page",
    "action_click_info":              "clicked info page",
    "action_click_progress":          "checked progress",
    "action_close_courseware":        "closed courseware",
    "action_close_forum":            "closed forum",
    "action_create_comment":         "created comments",
    "action_create_thread":          "created discussion threads",
    "action_load_video":             "loaded videos",
    "action_pause_video":            "paused videos",
    "action_play_video":             "played videos",
    "action_problem_check":          "checked problems",
    "action_problem_check_correct":  "answered problems correctly",
    "action_problem_check_incorrect": "answered problems incorrectly",
    "action_problem_get":            "viewed problems",
    "action_problem_save":           "saved problems",
    "action_reset_problem":          "reset problems",
    "action_seek_video":             "seeked within videos",
    "action_stop_video":             "stopped videos",
    "unique_session_count":          "had unique study sessions",
    "avg_nActions_per_session":      "averaged actions per session",
    "video_engagement":              "has a video engagement score of",
    "problem_engagement":            "has a problem engagement score of",
    "forum_engagement":              "has a forum engagement score of",
    "correct_ratio":                 "has a correct answer ratio of",
    "engagement_diversity":          "has an engagement diversity score of",
}


# ──────────────────────────────────────────────────────────────────────
#  PROMPT TEMPLATE
# ──────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """You are an experienced, caring academic advisor for online courses (MOOCs). A student shows the following engagement data:

{behavior_summary}

Risk Level: {risk_level}

Write a personalized intervention message (150-250 words) that:
1. Acknowledges what the student HAS done (be specific with numbers)
2. Identifies 2-3 specific areas for improvement based on the data
3. Gives concrete, actionable study tips
4. Is warm, encouraging, and motivating — not preachy
5. Ends with an encouraging sign-off

Write ONLY the message, no preamble or explanation."""


# ──────────────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def load_features(csv_path: str) -> pd.DataFrame:
    """Load the aggregated features CSV and validate columns."""
    if not os.path.exists(csv_path):
        print(f"[ERROR] Features CSV not found at: {csv_path}")
        print("        Run feature_engineering.py first, or provide the correct path.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded {len(df)} rows from {csv_path}")
    print(f"       Columns: {list(df.columns)}")

    # Check for label column
    label_col = None
    for candidate in ["truth", "label", "dropout", "target"]:
        if candidate in df.columns:
            label_col = candidate
            break

    if label_col is None:
        print("[WARN] No label column found (tried: truth, label, dropout, target).")
        print("       Will assign synthetic labels based on engagement heuristics.")
        df = assign_synthetic_labels(df)
        label_col = "truth"
    else:
        print(f"       Label column: '{label_col}'")
        print(f"       Label distribution:\n{df[label_col].value_counts().to_string()}")

    # Rename label column to 'truth' for consistency
    if label_col != "truth":
        df = df.rename(columns={label_col: "truth"})

    return df


def assign_synthetic_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Assign synthetic dropout labels based on engagement heuristics."""
    # Use total actions as a proxy for engagement
    action_cols = [c for c in df.columns if c.startswith("action_")]
    if action_cols:
        df["total_actions"] = df[action_cols].sum(axis=1)
        median_actions = df["total_actions"].median()
        df["truth"] = (df["total_actions"] < median_actions).astype(int)
        df = df.drop(columns=["total_actions"])
    else:
        # Fallback: random assignment with 76/24 split (typical MOOC dropout rate)
        n = len(df)
        labels = [1] * int(0.76 * n) + [0] * (n - int(0.76 * n))
        random.shuffle(labels)
        df["truth"] = labels
    return df


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived engagement features if raw columns exist."""
    # Video engagement: play + load + seek + pause
    video_cols = [c for c in ["action_play_video", "action_load_video",
                              "action_seek_video", "action_pause_video"]
                  if c in df.columns]
    if video_cols:
        df["video_engagement"] = df[video_cols].sum(axis=1)

    # Problem engagement: check + get + save
    problem_cols = [c for c in ["action_problem_check", "action_problem_get",
                                "action_problem_save"] if c in df.columns]
    if problem_cols:
        df["problem_engagement"] = df[problem_cols].sum(axis=1)

    # Forum engagement: click_forum + create_comment + create_thread
    forum_cols = [c for c in ["action_click_forum", "action_create_comment",
                              "action_create_thread"] if c in df.columns]
    if forum_cols:
        df["forum_engagement"] = df[forum_cols].sum(axis=1)

    # Correct ratio
    if "action_problem_check_correct" in df.columns and "action_problem_check" in df.columns:
        df["correct_ratio"] = np.where(
            df["action_problem_check"] > 0,
            df["action_problem_check_correct"] / df["action_problem_check"],
            0.0,
        )
        df["correct_ratio"] = df["correct_ratio"].round(2)

    # Engagement diversity: how many different types of activities
    activity_cols = [c for c in df.columns if c.startswith("action_") and c != "truth"]
    if activity_cols:
        df["engagement_diversity"] = (df[activity_cols] > 0).sum(axis=1)

    return df


def classify_risk(row: pd.Series) -> str:
    """Classify a student's risk level based on their features."""
    dropout = int(row.get("truth", 1))

    # Compute a simple engagement score
    engagement_score = 0
    for col in ["action_play_video", "action_problem_check", "action_click_courseware",
                "action_click_forum", "unique_session_count"]:
        if col in row.index:
            engagement_score += float(row[col])

    if dropout == 1 and engagement_score <= 5:
        return "HIGH"
    elif dropout == 1 and engagement_score > 5:
        return "MEDIUM"
    elif dropout == 0 and engagement_score > 15:
        return "LOW"
    else:
        return "EDGE_CASE"  # dropout=0 but low engagement


def create_behavior_summary(row: pd.Series) -> str:
    """Convert a row of features into a readable behavior summary."""
    parts = []
    for col in row.index:
        if col in ("truth", "username", "course_id", "session_id",
                    "timestamp", "time_difference", "enrollment_id",
                    "student_id", "user_id"):
            continue

        if col in FEATURE_LABELS:
            label = FEATURE_LABELS[col]
            value = row[col]

            # Format nicely
            if isinstance(value, float):
                value = round(value, 2)
                if value == int(value):
                    value = int(value)

            if "ratio" in col or "score" in col or "engagement" in label.lower():
                parts.append(f"- {label.capitalize()} {value}")
            else:
                parts.append(f"- {label.capitalize()} {value} times")
        elif col.startswith("action_") or col in ("unique_session_count", "avg_nActions_per_session"):
            clean_name = col.replace("_", " ").replace("action ", "")
            value = row[col]
            if isinstance(value, float):
                value = round(value, 2)
            parts.append(f"- {clean_name.capitalize()}: {value}")

    return "\n".join(parts) if parts else "No behavioral data available."


def sample_diverse_profiles(df: pd.DataFrame, num_samples: int = 500) -> pd.DataFrame:
    """
    Sample diverse student profiles across risk categories.
    Target distribution:
        ~200 HIGH risk (dropout=1, low engagement)
        ~150 MEDIUM risk (dropout=1, some engagement)
        ~100 LOW risk (dropout=0, active)
        ~50  EDGE CASE (dropout=0, declining engagement)
    """
    print(f"\n[INFO] Sampling {num_samples} diverse student profiles ...")

    # Classify all students
    df["risk_level"] = df.apply(classify_risk, axis=1)
    risk_counts = df["risk_level"].value_counts()
    print(f"       Risk distribution in full data:\n{risk_counts.to_string()}")

    # Target counts (proportional to num_samples)
    target = {
        "HIGH":      int(0.40 * num_samples),  # 200 @ 500
        "MEDIUM":    int(0.30 * num_samples),  # 150 @ 500
        "LOW":       int(0.20 * num_samples),  # 100 @ 500
        "EDGE_CASE": int(0.10 * num_samples),  #  50 @ 500
    }

    # Adjust to hit exact total
    diff = num_samples - sum(target.values())
    target["HIGH"] += diff

    sampled_dfs = []
    for risk, n_target in target.items():
        pool = df[df["risk_level"] == risk]
        if len(pool) == 0:
            print(f"[WARN] No students in '{risk}' category. Skipping.")
            continue

        n_actual = min(n_target, len(pool))
        if n_actual < n_target:
            print(f"[WARN] Only {len(pool)} students in '{risk}' (wanted {n_target}). "
                  f"Sampling with replacement.")
            sampled = pool.sample(n=n_target, replace=True, random_state=RANDOM_SEED)
        else:
            sampled = pool.sample(n=n_actual, random_state=RANDOM_SEED)

        sampled_dfs.append(sampled)
        print(f"       {risk:>10}: sampled {len(sampled)}")

    result = pd.concat(sampled_dfs, ignore_index=True).sample(
        frac=1, random_state=RANDOM_SEED
    ).reset_index(drop=True)
    print(f"       Total sampled: {len(result)}")
    return result


# ──────────────────────────────────────────────────────────────────────
#  OLLAMA API INTERACTION
# ──────────────────────────────────────────────────────────────────────
def check_ollama_health(base_url: str) -> bool:
    """Check if Ollama server is running and responsive."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=10)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            print(f"[INFO] Ollama is running. Available models: {model_names}")
            return True
    except requests.ConnectionError:
        pass
    except Exception as e:
        print(f"[WARN] Unexpected error checking Ollama: {e}")

    return False


def generate_advice(
    prompt: str,
    model: str,
    base_url: str,
    max_retries: int = MAX_RETRIES,
) -> str | None:
    """
    Call Ollama API to generate a response.
    Retries on failure with exponential backoff.
    Validates response is >= MIN_RESPONSE_WORDS words.
    """
    url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": 512,  # ~250 words
        },
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()

            data = resp.json()
            response_text = data.get("response", "").strip()

            # Validate minimum length
            word_count = len(response_text.split())
            if word_count < MIN_RESPONSE_WORDS:
                print(f"  [RETRY] Response too short ({word_count} words), retrying ...")
                time.sleep(RETRY_BACKOFF_BASE)
                continue

            return response_text

        except requests.exceptions.Timeout:
            wait_time = RETRY_BACKOFF_BASE * (2 ** attempt)
            print(f"  [RETRY] Timeout on attempt {attempt + 1}/{max_retries}. "
                  f"Waiting {wait_time:.1f}s ...")
            time.sleep(wait_time)

        except requests.exceptions.ConnectionError:
            wait_time = RETRY_BACKOFF_BASE * (2 ** attempt)
            print(f"  [RETRY] Connection error on attempt {attempt + 1}/{max_retries}. "
                  f"Waiting {wait_time:.1f}s ...")
            time.sleep(wait_time)

        except requests.exceptions.HTTPError as e:
            print(f"  [ERROR] HTTP error: {e}")
            if resp.status_code >= 500:
                wait_time = RETRY_BACKOFF_BASE * (2 ** attempt)
                time.sleep(wait_time)
                continue
            return None

        except json.JSONDecodeError:
            print(f"  [ERROR] Failed to parse Ollama response as JSON.")
            return None

    print(f"  [FAIL] All {max_retries} retries exhausted.")
    return None


# ──────────────────────────────────────────────────────────────────────
#  INSTRUCTION BUILDER
# ──────────────────────────────────────────────────────────────────────
def build_instruction(behavior_summary: str, risk_level: str) -> str:
    """Build the instruction string for the JSONL record."""
    return (
        "You are an academic advisor for an online course. Based on the "
        "following student behavior data, generate personalized study advice.\n\n"
        f"Student Profile: {behavior_summary}\n"
        f"Risk Level: {risk_level}\n\n"
        "Generate a warm, specific, actionable intervention message (150-250 words)."
    )


def build_prompt(behavior_summary: str, risk_level: str) -> str:
    """Build the full prompt to send to Ollama."""
    return PROMPT_TEMPLATE.format(
        behavior_summary=behavior_summary,
        risk_level=risk_level,
    )


# ──────────────────────────────────────────────────────────────────────
#  CHECKPOINT / RESUME LOGIC
# ──────────────────────────────────────────────────────────────────────
def get_checkpoint_path(output_dir: str) -> str:
    return os.path.join(output_dir, "_decoder_checkpoint.jsonl")


def save_checkpoint(records: list[dict], output_dir: str):
    """Save intermediate results for crash recovery."""
    os.makedirs(output_dir, exist_ok=True)
    path = get_checkpoint_path(output_dir)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  [CHECKPOINT] Saved {len(records)} records → {path}")


def load_checkpoint(output_dir: str) -> list[dict]:
    """Load records from checkpoint file if it exists."""
    path = get_checkpoint_path(output_dir)
    if not os.path.exists(path):
        return []

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"[INFO] Resumed from checkpoint: {len(records)} records loaded from {path}")
    return records


# ──────────────────────────────────────────────────────────────────────
#  TRAIN/VAL/TEST SPLIT AND SAVE
# ──────────────────────────────────────────────────────────────────────
def split_and_save(records: list[dict], output_dir: str):
    """Split records 80/10/10 and save as separate JSONL files."""
    random.shuffle(records)

    n = len(records)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    # n_test = remainder

    train_records = records[:n_train]
    val_records = records[n_train:n_train + n_val]
    test_records = records[n_train + n_val:]

    splits = {
        "decoder_train.jsonl": train_records,
        "decoder_val.jsonl":   val_records,
        "decoder_test.jsonl":  test_records,
    }

    os.makedirs(output_dir, exist_ok=True)
    for filename, split_records in splits.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            for rec in split_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {filename}: {len(split_records)} records → {path}")

    return splits


# ──────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────
def main(args):
    print("=" * 60)
    print("  MOOC Dropout — Decoder Training Data Generator")
    print("=" * 60)

    set_seed(RANDOM_SEED)

    # ── Check Ollama ─────────────────────────────────────────────────
    print(f"\n[1/5] Checking Ollama server at {args.ollama_url} ...")
    if not check_ollama_health(args.ollama_url):
        print(f"[ERROR] Cannot connect to Ollama at {args.ollama_url}")
        print("        Please start Ollama with: ollama serve")
        print(f"        And pull the model with: ollama pull {args.model}")
        sys.exit(1)

    # ── Load features ────────────────────────────────────────────────
    print(f"\n[2/5] Loading features from {args.features_csv} ...")
    df = load_features(args.features_csv)
    df = compute_derived_features(df)

    # ── Sample profiles ──────────────────────────────────────────────
    print(f"\n[3/5] Sampling {args.num_samples} diverse student profiles ...")
    sampled = sample_diverse_profiles(df, args.num_samples)

    # ── Resume from checkpoint if requested ──────────────────────────
    records = []
    start_idx = 0
    if args.resume:
        records = load_checkpoint(args.output_dir)
        start_idx = len(records)
        if start_idx >= len(sampled):
            print("[INFO] All samples already generated. Proceeding to split.")
        else:
            print(f"[INFO] Resuming from sample {start_idx + 1}/{len(sampled)}")

    # ── Generate advice messages ─────────────────────────────────────
    print(f"\n[4/5] Generating advice messages via Ollama ({args.model}) ...")
    print(f"       Samples to generate: {len(sampled) - start_idx}")
    print(f"       Temperature: {TEMPERATURE}")
    print(f"       Min words: {MIN_RESPONSE_WORDS}")
    print(f"       Checkpoint every: {CHECKPOINT_INTERVAL} samples\n")

    failed_count = 0
    pbar = tqdm(
        range(start_idx, len(sampled)),
        desc="Generating",
        initial=start_idx,
        total=len(sampled),
    )

    for idx in pbar:
        row = sampled.iloc[idx]
        risk_level = row["risk_level"]
        behavior_summary = create_behavior_summary(row)

        # Build prompt and instruction
        prompt = build_prompt(behavior_summary, risk_level)
        instruction = build_instruction(
            # Flatten the behavior summary for the instruction field
            behavior_summary.replace("\n", " ").replace("- ", ""),
            risk_level,
        )

        # Call Ollama
        response = generate_advice(prompt, args.model, args.ollama_url)

        if response is None:
            failed_count += 1
            pbar.set_postfix({"failed": failed_count})
            continue

        record = {
            "instruction": instruction,
            "input": "",
            "output": response,
        }
        records.append(record)

        # Periodic checkpoint
        if len(records) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(records, args.output_dir)

        pbar.set_postfix({
            "generated": len(records),
            "failed": failed_count,
            "words": len(response.split()),
        })

    # Final checkpoint
    save_checkpoint(records, args.output_dir)

    print(f"\n[INFO] Generation complete:")
    print(f"       Successfully generated: {len(records)}")
    print(f"       Failed:                 {failed_count}")

    if len(records) == 0:
        print("[ERROR] No records generated. Check Ollama connection and model.")
        sys.exit(1)

    # ── Split and save ───────────────────────────────────────────────
    print(f"\n[5/5] Splitting 80/10/10 and saving ...")
    splits = split_and_save(records, args.output_dir)

    # ── Summary statistics ───────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  GENERATION SUMMARY")
    print("─" * 50)
    total_words = sum(len(r["output"].split()) for r in records)
    avg_words = total_words / len(records) if records else 0
    print(f"  Total records:         {len(records)}")
    print(f"  Average response:      {avg_words:.0f} words")
    print(f"  Train split:           {len(splits['decoder_train.jsonl'])}")
    print(f"  Validation split:      {len(splits['decoder_val.jsonl'])}")
    print(f"  Test split:            {len(splits['decoder_test.jsonl'])}")
    print(f"  Output directory:      {args.output_dir}")

    # Clean up checkpoint
    ckpt_path = get_checkpoint_path(args.output_dir)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"  Cleaned up checkpoint: {ckpt_path}")

    print("\n🎉 Decoder training data generation complete!\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic decoder training data for MOOC dropout advice",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python generate_decoder_data.py --features_csv data/features.csv

  # Custom model and sample count
  python generate_decoder_data.py \\
      --features_csv data/features.csv \\
      --model llama3:8b \\
      --num_samples 200

  # Resume after a crash
  python generate_decoder_data.py \\
      --features_csv data/features.csv \\
      --resume
        """,
    )

    parser.add_argument(
        "--features_csv", type=str, default="data/features.csv",
        help="Path to the aggregated features CSV (default: data/features.csv)",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data",
        help="Output directory for JSONL files (default: data)",
    )
    parser.add_argument(
        "--model", type=str, default="llama3",
        help="Ollama model name (default: llama3)",
    )
    parser.add_argument(
        "--ollama_url", type=str, default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--num_samples", type=int, default=500,
        help="Number of samples to generate (default: 500)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume generation from checkpoint",
    )

    main(parser.parse_args())
