"""Statistics, probability fundamentals, and reproducible train/val/test splitting.

Demonstrates:
- Mean, median, variance, and standard deviation (sample ddof=1 vs population ddof=0)
- Empirical and conditional probability fundamentals
- Reproducible 70 / 15 / 15 train / validation / test splitting
- Stratified vs. non-stratified splitting across random seeds

Run from inside Day_04/:
    python -m src.stats_and_splits
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = Path("..") / "Day_03" / "data" / "student_performance.csv"


def compute_descriptive_stats(values: pd.Series | np.ndarray | list[float]) -> dict[str, float]:
    """Compute mean, median, variance, and standard deviation ignoring NaNs.

    Uses sample variance/std (``ddof=1``) as standard in statistical estimation.

    Raises:
        ValueError: If fewer than 2 valid numeric values remain.
    """
    arr = np.asarray(values, dtype=float)
    clean = arr[~np.isnan(arr)]
    if clean.size < 2:
        raise ValueError("At least 2 non-NaN numeric values are required for sample variance/std.")

    return {
        "count": int(clean.size),
        "mean": round(float(np.mean(clean)), 4),
        "median": round(float(np.median(clean)), 4),
        "variance_sample": round(float(np.var(clean, ddof=1)), 4),
        "std_sample": round(float(np.std(clean, ddof=1)), 4),
        "variance_pop": round(float(np.var(clean, ddof=0)), 4),
        "std_pop": round(float(np.std(clean, ddof=0)), 4),
    }


def _interpret_skewness(skew_value: float) -> str:
    """Return a plain-English label for sample skewness."""
    abs_skew = abs(skew_value)
    if abs_skew < 0.5:
        return "approximately symmetric"
    direction = "right-skewed" if skew_value > 0 else "left-skewed"
    strength = "moderately" if abs_skew < 1.0 else "strongly"
    return f"{strength} {direction}"


def compute_distribution_analysis(
    values: pd.Series | np.ndarray | list[float],
    bins: int = 6,
) -> dict[str, Any]:
    """Analyze frequency distribution, skewness, and IQR outliers for a numeric series.

    Uses the standard Tukey fence rule:
        - Lower fence: ``Q1 - 1.5 * IQR``
        - Upper fence: ``Q3 + 1.5 * IQR``

    Raises:
        ValueError: If fewer than 2 valid numeric values remain or ``bins < 1``.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1.")

    arr = np.asarray(values, dtype=float)
    clean = arr[~np.isnan(arr)]
    if clean.size < 2:
        raise ValueError("At least 2 non-NaN numeric values are required for distribution analysis.")

    series = pd.Series(clean)
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outlier_values = sorted(
        round(float(val), 2) for val in clean if val < lower_fence or val > upper_fence
    )

    skew_raw = series.skew() if clean.size >= 3 and series.nunique() > 1 else 0.0
    skew_val = 0.0 if pd.isna(skew_raw) else round(float(skew_raw), 4)

    counts, edges = np.histogram(clean, bins=bins)
    total = int(clean.size)
    freq_dist = [
        {
            "range": f"{edges[idx]:.2f} - {edges[idx + 1]:.2f}",
            "count": int(counts[idx]),
            "percentage": round((int(counts[idx]) / total) * 100, 2),
        }
        for idx in range(len(counts))
    ]

    return {
        "count": total,
        "skewness": skew_val,
        "skewness_interpretation": _interpret_skewness(skew_val),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower_fence, 4),
        "upper_fence": round(upper_fence, 4),
        "outlier_count": len(outlier_values),
        "outliers": outlier_values,
        "frequency_distribution": freq_dist,
    }


def compute_probabilities(df: pd.DataFrame) -> dict[str, float]:
    """Compute empirical and conditional probabilities on deduplicated student data."""
    if df.empty:
        raise ValueError("Cannot compute probabilities from an empty DataFrame.")

    dedup = df.drop_duplicates().copy()
    n = len(dedup)

    p_pass = float((dedup["passed"] == "Yes").mean())
    p_fail = float((dedup["passed"] == "No").mean())

    high_study = dedup.dropna(subset=["study_hours"])
    study_ge_4 = high_study[high_study["study_hours"] >= 4.0]
    p_study_ge_4 = float(len(study_ge_4) / len(high_study)) if len(high_study) else 0.0
    p_pass_given_study_ge_4 = (
        float((study_ge_4["passed"] == "Yes").mean()) if len(study_ge_4) else 0.0
    )

    study_lt_4 = high_study[high_study["study_hours"] < 4.0]
    p_pass_given_study_lt_4 = (
        float((study_lt_4["passed"] == "Yes").mean()) if len(study_lt_4) else 0.0
    )

    return {
        "unique_students": int(n),
        "P(passed=Yes)": round(p_pass, 4),
        "P(passed=No)": round(p_fail, 4),
        "P(study_hours>=4)": round(p_study_ge_4, 4),
        "P(passed=Yes | study_hours>=4)": round(p_pass_given_study_ge_4, 4),
        "P(passed=Yes | study_hours<4)": round(p_pass_given_study_lt_4, 4),
    }


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "passed",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = True,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into reproducible train, validation, and test sets.

    Raises:
        ValueError: If ratios do not sum to 1.0, any ratio is non-positive,
            or ``target_col`` is missing.
    """
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be strictly positive.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    temp_ratio = val_ratio + test_ratio
    strat_target = df[target_col] if stratify else None

    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=strat_target,
        random_state=random_state,
    )

    # Split remaining temp set into val and test proportionally
    relative_test_ratio = test_ratio / temp_ratio
    strat_temp = temp_df[target_col] if stratify else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=strat_temp,
        random_state=random_state,
    )

    return train_df.copy(), val_df.copy(), test_df.copy()


def summarize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "passed",
    positive_label: str = "Yes",
) -> dict[str, Any]:
    """Return row counts and positive-class ratios for each split."""
    total = len(train_df) + len(val_df) + len(test_df)
    summary: dict[str, Any] = {}
    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        pos_rate = float((part[target_col] == positive_label).mean()) if len(part) else 0.0
        summary[name] = {
            "rows": int(len(part)),
            "fraction": round(len(part) / total, 4) if total else 0.0,
            "positive_count": int((part[target_col] == positive_label).sum()),
            "positive_rate": round(pos_rate, 4),
        }
    return summary


def main() -> int:
    """Run statistics, probability, and split comparison demo."""
    data_path = Path(__file__).resolve().parent.parent.parent / "Day_03" / "data" / "student_performance.csv"
    df = pd.read_csv(data_path).drop_duplicates().copy()

    print("=== 1. DESCRIPTIVE STATISTICS (deduplicated final_score) ===")
    print(compute_descriptive_stats(df["final_score"]))

    print("\n=== 1b. DISTRIBUTION ANALYSIS (final_score) ===")
    dist = compute_distribution_analysis(df["final_score"])
    print(
        f"  Skewness: {dist['skewness']} ({dist['skewness_interpretation']}) | "
        f"IQR: {dist['iqr']} | Fences: [{dist['lower_fence']}, {dist['upper_fence']}] | "
        f"Outliers: {dist['outliers']}"
    )
    for bucket in dist["frequency_distribution"]:
        print(f"  [{bucket['range']:>13s}] count={bucket['count']:2d} ({bucket['percentage']:5.2f}%)")

    print("\n=== 2. PROBABILITY FUNDAMENTALS ===")
    for key, value in compute_probabilities(df).items():
        print(f"  {key:32s}: {value}")

    print("\n=== 3. STRATIFIED vs. NON-STRATIFIED SPLIT (seed=42, 70/15/15) ===")
    overall_rate = float((df["passed"] == "Yes").mean())
    print(f"  Overall P(passed=Yes): {overall_rate:.4f}")

    strat_splits = split_dataset(df, stratify=True, random_state=42)
    rand_splits = split_dataset(df, stratify=False, random_state=42)

    print("\n  Stratified split:")
    for split_name, info in summarize_splits(*strat_splits).items():
        print(f"    {split_name:10s}: {info}")

    print("\n  Non-stratified (random) split:")
    for split_name, info in summarize_splits(*rand_splits).items():
        print(f"    {split_name:10s}: {info}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
