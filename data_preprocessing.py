"""
data_preprocessing.py — MOOC Dropout Prediction (Encoder Data Prep)
===================================================================
Converts the XuetangX numeric feature CSV into natural-language sentences
that DistilBERT can understand, handles 76% class imbalance, and saves
tokenised HuggingFace Datasets to disk.

Usage:
    python data_preprocessing.py \
        --features_csv data/features.csv \
        --label_col truth \
        --output_dir processed_data \
        --max_length 128 \
        --balance_strategy undersample   # or "weighted" to keep all rows

Expected CSV layout:
    enrollment_id, course_id, feat_1, feat_2, ..., feat_N, truth
    The script auto-detects every numeric column (excluding IDs & label)
    and converts them into a readable sentence.
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import DistilBertTokenizerFast

# ──────────────────────────────────────────────────────────────────────
#  1.  HUMAN-READABLE COLUMN MAPPINGS
#     Map cryptic feature names → plain English phrases.
#     Add / edit entries to match YOUR CSV's column names exactly.
# ──────────────────────────────────────────────────────────────────────
COLUMN_TO_PHRASE = {
    # === Click actions ===
    "action_click_about":         "viewed the about page",
    "action_click_courseware":    "clicked on courseware",
    "action_click_forum":         "visited the forum",
    "action_click_info":          "checked course info",
    "action_click_progress":      "checked their progress",
    # === Close actions ===
    "action_close_courseware":    "closed courseware pages",
    "action_close_forum":         "closed forum pages",
    # === Forum actions ===
    "action_create_comment":      "created comments",
    "action_create_thread":       "created discussion threads",
    "action_delete_comment":      "deleted comments",
    "action_delete_thread":       "deleted threads",
    # === Video actions ===
    "action_load_video":          "loaded videos",
    "action_pause_video":         "paused videos",
    "action_play_video":          "played videos",
    "action_seek_video":          "seeked through videos",
    "action_stop_video":          "stopped videos",
    # === Problem actions ===
    "action_problem_check":       "checked problems",
    "action_problem_check_correct":   "answered problems correctly",
    "action_problem_check_incorrect": "answered problems incorrectly",
    "action_problem_get":         "fetched problems",
    "action_problem_save":        "saved problem answers",
    "action_reset_problem":       "reset problems",
    # === Session/Time features ===
    "unique_session_count":       "had unique study sessions",
    "avg_nActions_per_session":   "averaged actions per session of",
    "time_difference":            "had a time span of",
    # === Derived features ===
    "total_actions":              "had total actions of",
    "video_engagement":           "had video engagement score of",
    "problem_engagement":         "had problem engagement score of",
    "forum_engagement":           "had forum engagement score of",
    "correct_ratio":              "had a correct answer ratio of",
    "engagement_diversity":       "engaged in different activity types",
    # === Demographics (from user_info merge) ===
    "age":                        "is aged",
    "gender":                     "has gender",
    "education":                  "has education level",

    # Fallback: any column not listed here will be auto-phrased
}


def auto_phrase(col_name: str) -> str:
    """Generate a reasonable phrase from a column name not in the mapping."""
    clean = col_name.replace("_", " ").replace("-", " ").strip()
    return f"had {clean}"


# ──────────────────────────────────────────────────────────────────────
#  2.  ROW → SENTENCE CONVERTER
# ──────────────────────────────────────────────────────────────────────
def row_to_sentence(row: pd.Series, feature_cols: list[str]) -> str:
    """
    Convert one row of features into a natural language sentence.

    Handles both numeric and string/categorical columns (e.g., gender,
    education) gracefully — numeric values get 'times' suffix where
    appropriate, while string values are included as-is.

    Example output:
        "This student clicked on courseware 24 times, played videos 8 times,
         had total actions of 47, has gender male, and is aged 25."
    """
    parts = []
    for col in feature_cols:
        value = row[col]

        # Skip NaN/None values
        if pd.isna(value):
            continue

        # Determine if value is numeric or string
        is_numeric = isinstance(value, (int, float, np.integer, np.floating))

        # Round floats to 1 decimal for readability
        if isinstance(value, (float, np.floating)):
            value = round(float(value), 1)
            # Drop .0 for whole numbers
            if value == int(value):
                value = int(value)

        phrase = COLUMN_TO_PHRASE.get(col, auto_phrase(col))

        if not is_numeric:
            # String/categorical values: never append 'times'
            parts.append(f"{phrase} {value}")
        elif phrase.startswith("had ") or phrase.startswith("is ") or phrase.startswith("has "):
            parts.append(f"{phrase} {value}")
        elif "averaged" in phrase or "spent" in phrase or "engaged" in phrase:
            parts.append(f"{phrase} {value}")
        else:
            parts.append(f"{phrase} {value} times")

    if not parts:
        return "This student had no recorded activity."

    sentence = "This student " + ", ".join(parts[:-1])
    if len(parts) > 1:
        sentence += f", and {parts[-1]}."
    else:
        sentence += f"{parts[0]}."

    return sentence


# ──────────────────────────────────────────────────────────────────────
#  3.  CLASS IMBALANCE HANDLING
# ──────────────────────────────────────────────────────────────────────
def compute_class_weights(labels: np.ndarray) -> dict:
    """
    Compute inverse-frequency class weights.
    Returns dict {0: weight, 1: weight} for CrossEntropyLoss.
    """
    counts = Counter(labels)
    total = len(labels)
    weights = {cls: total / (len(counts) * count) for cls, count in counts.items()}
    print(f"[INFO] Class weights: {weights}")
    return weights


def undersample_majority(df: pd.DataFrame, label_col: str,
                         random_state: int = 42) -> pd.DataFrame:
    """
    Undersample the majority class (dropout=1, 76%) to match minority.
    """
    counts = df[label_col].value_counts()
    minority_class = counts.idxmin()
    majority_class = counts.idxmax()
    n_minority = counts[minority_class]

    print(f"[INFO] Before undersampling: {dict(counts)}")

    df_minority = df[df[label_col] == minority_class]
    df_majority = df[df[label_col] == majority_class].sample(
        n=n_minority, random_state=random_state
    )

    df_balanced = pd.concat([df_minority, df_majority]).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    new_counts = df_balanced[label_col].value_counts()
    print(f"[INFO] After undersampling:  {dict(new_counts)}")
    return df_balanced


# ──────────────────────────────────────────────────────────────────────
#  4.  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────
def main(args):
    print("=" * 60)
    print("  MOOC Dropout Encoder — Data Preprocessing")
    print("=" * 60)

    # ── Load CSV ─────────────────────────────────────────────────────
    print(f"\n[1/6] Loading {args.features_csv} ...")
    df = pd.read_csv(args.features_csv)
    print(f"       Shape: {df.shape}")
    print(f"       Columns: {list(df.columns)}")
    print(f"       Label distribution:\n{df[args.label_col].value_counts()}")

    # ── Identify feature columns ─────────────────────────────────────
    # Exclude IDs and the label column; keep only numeric columns
    id_cols = {"username", "user_id", "course_id", "session_id", args.label_col}
    feature_cols = [
        c for c in df.columns
        if c not in id_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    print(f"\n[2/6] Detected {len(feature_cols)} numeric feature columns:")
    for i, col in enumerate(feature_cols, 1):
        print(f"       {i:>3}. {col}")

    # ── Convert rows to sentences ────────────────────────────────────
    print(f"\n[3/6] Converting {len(df)} rows to natural language sentences ...")
    df["text"] = df.apply(lambda r: row_to_sentence(r, feature_cols), axis=1)
    df["label"] = df[args.label_col].astype(int)

    # Print a few examples
    print("\n       Sample sentences:")
    for i in range(min(3, len(df))):
        label_str = "DROPOUT" if df.iloc[i]["label"] == 1 else "RETAINED"
        print(f"       [{label_str}] {df.iloc[i]['text'][:120]}...")

    # ── Handle class imbalance ───────────────────────────────────────
    print(f"\n[4/6] Handling class imbalance (strategy={args.balance_strategy}) ...")
    class_weights = compute_class_weights(df["label"].values)

    if args.balance_strategy == "undersample":
        df = undersample_majority(df, "label")
        # Recompute weights after undersampling (should be ~1.0 each)
        class_weights = compute_class_weights(df["label"].values)

    # Save class weights for the training script
    weights_path = os.path.join(args.output_dir, "class_weights.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(weights_path, "w") as f:
        json.dump({str(k): v for k, v in class_weights.items()}, f, indent=2)
    print(f"       Saved class weights → {weights_path}")

    # ── Stratified split ─────────────────────────────────────────────
    print(f"\n[5/6] Splitting 80/10/10 (stratified) ...")
    train_df, temp_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
    )
    print(f"       Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}")

    # ── Tokenise ─────────────────────────────────────────────────────
    print(f"\n[6/6] Tokenising with DistilBertTokenizerFast (max_length={args.max_length}) ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
        )

    dataset = DatasetDict({
        "train": Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True)),
        "val":   Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True)),
        "test":  Dataset.from_pandas(test_df[["text", "label"]].reset_index(drop=True)),
    })

    dataset = dataset.map(tokenize, batched=True, batch_size=512,
                          desc="Tokenising")
    dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # ── Save to disk ─────────────────────────────────────────────────
    dataset.save_to_disk(args.output_dir)
    print(f"\n✅  Saved tokenised dataset → {args.output_dir}/")
    print(f"    Splits: {list(dataset.keys())}")
    print(f"    Columns: {dataset['train'].column_names}")
    print(f"    Example tokenised length: {len(dataset['train'][0]['input_ids'])}")

    # Save feature column list for reproducibility
    meta = {
        "feature_columns": feature_cols,
        "label_column": args.label_col,
        "balance_strategy": args.balance_strategy,
        "max_length": args.max_length,
        "num_train": len(train_df),
        "num_val": len(val_df),
        "num_test": len(test_df),
    }
    with open(os.path.join(args.output_dir, "preprocessing_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n🎉 Data preprocessing complete. Ready to train.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MOOC Dropout — Preprocess XuetangX features for DistilBERT"
    )
    parser.add_argument("--features_csv", type=str, required=True,
                        help="Path to the feature-engineered CSV file")
    parser.add_argument("--label_col", type=str, default="truth",
                        help="Name of the binary label column (default: truth)")
    parser.add_argument("--output_dir", type=str, default="processed_data",
                        help="Where to save the tokenised HF dataset")
    parser.add_argument("--max_length", type=int, default=128,
                        help="Max token length for DistilBERT (default: 128)")
    parser.add_argument("--balance_strategy", type=str, default="undersample",
                        choices=["undersample", "weighted"],
                        help="'undersample' majority class, or 'weighted' loss")
    main(parser.parse_args())
