"""
feature_engineering.py — MOOC Dropout Prediction (Feature Engineering)
======================================================================
Loads the raw XuetangX CSVs, merges Train + Test for maximum data,
optionally merges user demographics from user_info.csv, engineers
derived features, and saves a clean feature CSV for downstream use.

Usage:
    python feature_engineering.py \
        --train_csv mooc-data-XuetangX/Train.csv \
        --test_csv mooc-data-XuetangX/Test.csv \
        --user_info_csv "mooc-data-XuetangX/user_info (1).csv" \
        --output_csv data/features.csv

Note: Each row in the raw CSVs is already at the ENROLLMENT level
(one row per username + course_id), so no heavy aggregation is needed.
"""

import argparse
import os
import sys
import logging

import pandas as pd
import numpy as np

# ──────────────────────────────────────────────────────────────────────
#  Logging setup
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
#  Column groups (must match the raw CSV exactly)
# ──────────────────────────────────────────────────────────────────────
ACTION_COLS = [
    "action_click_about",
    "action_click_courseware",
    "action_click_forum",
    "action_click_info",
    "action_click_progress",
    "action_close_courseware",
    "action_close_forum",
    "action_create_comment",
    "action_create_thread",
    "action_delete_comment",
    "action_delete_thread",
    "action_load_video",
    "action_pause_video",
    "action_play_video",
    "action_problem_check",
    "action_problem_check_correct",
    "action_problem_check_incorrect",
    "action_problem_get",
    "action_problem_save",
    "action_reset_problem",
    "action_seek_video",
    "action_stop_video",
]

VIDEO_COLS = [
    "action_load_video",
    "action_play_video",
    "action_pause_video",
    "action_seek_video",
    "action_stop_video",
]

PROBLEM_COLS = [
    "action_problem_check",
    "action_problem_get",
    "action_problem_save",
    "action_reset_problem",
]

FORUM_COLS = [
    "action_click_forum",
    "action_create_comment",
    "action_create_thread",
]


# ──────────────────────────────────────────────────────────────────────
#  Helper functions
# ──────────────────────────────────────────────────────────────────────
def load_csv_safe(path: str, description: str) -> pd.DataFrame:
    """Load a CSV with basic validation and logging."""
    logger.info(f"Loading {description}: {path}")
    if not os.path.isfile(path):
        logger.error(f"File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    logger.info(f"  → Shape: {df.shape}")
    logger.info(f"  → Columns: {list(df.columns)}")

    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all derived feature columns to the DataFrame."""

    # Ensure action columns exist; fill missing ones with 0
    for col in ACTION_COLS:
        if col not in df.columns:
            logger.warning(f"  Missing action column '{col}', filling with 0")
            df[col] = 0

    # 1. total_actions: sum of all action_* columns
    df["total_actions"] = df[ACTION_COLS].sum(axis=1)

    # 2. video_engagement
    df["video_engagement"] = df[VIDEO_COLS].sum(axis=1)

    # 3. problem_engagement
    df["problem_engagement"] = df[PROBLEM_COLS].sum(axis=1)

    # 4. forum_engagement
    df["forum_engagement"] = df[FORUM_COLS].sum(axis=1)

    # 5. correct_ratio: proportion of correct problem checks
    df["correct_ratio"] = (
        df["action_problem_check_correct"]
        / (df["action_problem_check"] + 1e-8)
    )

    # 6. engagement_diversity: count of non-zero action types
    df["engagement_diversity"] = (df[ACTION_COLS] > 0).sum(axis=1)

    logger.info("  → Added derived features: total_actions, video_engagement, "
                "problem_engagement, forum_engagement, correct_ratio, "
                "engagement_diversity")
    return df


def merge_user_info(df: pd.DataFrame, user_info_path: str) -> pd.DataFrame:
    """
    Attempt to merge user demographics from user_info.csv.
    user_info uses 'user_id' while Train/Test use 'username' — both
    are numeric IDs, so we merge on username == user_id.
    """
    if not os.path.isfile(user_info_path):
        logger.warning(f"User info file not found: {user_info_path}")
        logger.warning("  Skipping user info merge.")
        return df

    logger.info(f"Loading user info: {user_info_path}")
    user_df = pd.read_csv(user_info_path)
    user_df.columns = user_df.columns.str.strip()
    logger.info(f"  → Shape: {user_df.shape}")
    logger.info(f"  → Columns: {list(user_df.columns)}")

    # Deduplicate user_info by user_id (keep first occurrence)
    if "user_id" in user_df.columns:
        user_df = user_df.drop_duplicates(subset=["user_id"], keep="first")
    else:
        logger.warning("  'user_id' column not found in user_info. Skipping merge.")
        return df

    # Merge: username (main df) ↔ user_id (user_info)
    original_len = len(df)
    df = df.merge(
        user_df, left_on="username", right_on="user_id", how="left"
    )

    matched = df["user_id"].notna().sum()
    logger.info(f"  → Merged user info: {matched}/{original_len} rows matched "
                f"({100 * matched / original_len:.1f}%)")

    # Derive age from birth year
    if "birth" in df.columns:
        # birth is a year (e.g. 1995); compute age relative to 2026
        df["birth"] = pd.to_numeric(df["birth"], errors="coerce")
        df["age"] = 2026 - df["birth"]
        # Clamp unreasonable ages
        df.loc[df["age"] < 10, "age"] = np.nan
        df.loc[df["age"] > 100, "age"] = np.nan
        logger.info(f"  → Derived 'age' column (median={df['age'].median():.0f}, "
                    f"missing={df['age'].isna().sum()})")

    # Clean up: drop duplicate user_id column if username already exists
    if "user_id" in df.columns and "username" in df.columns:
        df = df.drop(columns=["user_id"])

    return df


def print_summary(df: pd.DataFrame, label_col: str) -> None:
    """Print dataset statistics."""
    print("\n" + "=" * 60)
    print("  DATASET SUMMARY")
    print("=" * 60)

    print(f"\n  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    if label_col in df.columns:
        print(f"\n  Class distribution ('{label_col}'):")
        dist = df[label_col].value_counts().sort_index()
        total = len(df)
        for val, count in dist.items():
            print(f"    {val}: {count:>10,}  ({100 * count / total:.1f}%)")

    # Numeric feature summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    skip_cols = {"username", "course_id", label_col}
    feature_cols = [c for c in numeric_cols if c not in skip_cols]

    if feature_cols:
        print(f"\n  Feature statistics ({len(feature_cols)} numeric features):")
        stats = df[feature_cols].describe().T[["mean", "std", "min", "50%", "max"]]
        stats.columns = ["Mean", "Std", "Min", "Median", "Max"]
        # Print top features by mean
        pd.set_option("display.float_format", lambda x: f"{x:.2f}")
        print(stats.to_string(max_rows=40))

    # Check for missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"\n  Columns with missing values:")
        for col, n in missing.items():
            print(f"    {col}: {n:,} missing ({100 * n / len(df):.1f}%)")
    else:
        print("\n  No missing values ✓")

    print("\n" + "=" * 60)


# ──────────────────────────────────────────────────────────────────────
#  Main pipeline
# ──────────────────────────────────────────────────────────────────────
def main(args):
    print("=" * 60)
    print("  MOOC Dropout — Feature Engineering Pipeline")
    print("=" * 60)

    # ── Step 1: Load Train and Test CSVs ─────────────────────────────
    print()
    train_df = load_csv_safe(args.train_csv, "Train CSV")
    test_df = load_csv_safe(args.test_csv, "Test CSV")

    # ── Step 2: Merge Train + Test ───────────────────────────────────
    logger.info("Merging Train + Test for maximum training data ...")
    # Verify both have the same columns
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)
    if train_cols != test_cols:
        logger.warning(f"  Column mismatch!")
        logger.warning(f"  In Train only: {train_cols - test_cols}")
        logger.warning(f"  In Test only:  {test_cols - train_cols}")
        # Use intersection of columns
        common_cols = list(train_cols & test_cols)
        train_df = train_df[common_cols]
        test_df = test_df[common_cols]

    df = pd.concat([train_df, test_df], ignore_index=True)
    logger.info(f"  → Combined shape: {df.shape}")

    # ── Step 3: Drop session_id column ───────────────────────────────
    if "session_id" in df.columns:
        logger.info("Dropping 'session_id' column (concatenated hashes, not useful)")
        df = df.drop(columns=["session_id"])

    # ── Step 4: Drop timestamp column (raw string, not useful) ───────
    if "timestamp" in df.columns:
        logger.info("Dropping 'timestamp' column (raw timestamp string)")
        df = df.drop(columns=["timestamp"])

    # ── Step 5: Check and clean label column ─────────────────────────
    label_col = args.label_col
    if label_col not in df.columns:
        logger.error(f"Label column '{label_col}' not found in data!")
        logger.error(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    # Drop rows with missing labels
    n_missing_labels = df[label_col].isna().sum()
    if n_missing_labels > 0:
        logger.warning(f"  Dropping {n_missing_labels} rows with missing labels")
        df = df.dropna(subset=[label_col])

    df[label_col] = df[label_col].astype(int)

    # ── Step 6: Remove duplicates ────────────────────────────────────
    n_before = len(df)
    df = df.drop_duplicates(subset=["username", "course_id"], keep="first")
    n_after = len(df)
    if n_before != n_after:
        logger.info(f"  Removed {n_before - n_after:,} duplicate "
                    f"(username, course_id) rows")

    # ── Step 7: Merge user info ──────────────────────────────────────
    if args.user_info_csv:
        df = merge_user_info(df, args.user_info_csv)

    # ── Step 8: Fill NaN in numeric columns with 0 ───────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n_filled = df[numeric_cols].isna().sum().sum()
    if n_filled > 0:
        logger.info(f"  Filling {n_filled:,} NaN values in numeric columns with 0")
        df[numeric_cols] = df[numeric_cols].fillna(0)

    # ── Step 9: Add derived features ─────────────────────────────────
    logger.info("Engineering derived features ...")
    df = add_derived_features(df)

    # ── Step 10: Save output ─────────────────────────────────────────
    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Saving features to: {args.output_csv}")
    df.to_csv(args.output_csv, index=False)
    file_size_mb = os.path.getsize(args.output_csv) / (1024 * 1024)
    logger.info(f"  → Saved {file_size_mb:.1f} MB")

    # ── Step 11: Print summary ───────────────────────────────────────
    print_summary(df, label_col)

    print(f"\n✅  Feature engineering complete.")
    print(f"    Output: {args.output_csv}")
    print(f"    Shape:  {df.shape[0]:,} rows × {df.shape[1]} columns")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MOOC Dropout — Feature Engineering for XuetangX data"
    )
    parser.add_argument(
        "--train_csv", type=str, required=True,
        help="Path to Train.csv (e.g., mooc-data-XuetangX/Train.csv)"
    )
    parser.add_argument(
        "--test_csv", type=str, required=True,
        help="Path to Test.csv (e.g., mooc-data-XuetangX/Test.csv)"
    )
    parser.add_argument(
        "--user_info_csv", type=str,
        default="mooc-data-XuetangX/user_info (1).csv",
        help="Path to user_info.csv for demographic merge (optional)"
    )
    parser.add_argument(
        "--label_col", type=str, default="truth",
        help="Name of the binary label column (default: truth)"
    )
    parser.add_argument(
        "--output_csv", type=str, default="data/features.csv",
        help="Output path for the feature CSV (default: data/features.csv)"
    )

    main(parser.parse_args())
