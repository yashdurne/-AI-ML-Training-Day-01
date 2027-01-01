"""Dataset Audit & Data Leakage Detection Tool (Day 04 Practical Assignment).

Checks:
1. Exact duplicate rows and ID-column duplicate contamination across splits
2. Naive split (before deduplication) vs. valid split (after deduplication)
3. Direct target-leakage indicators (deterministic rule match / near-perfect |r|)
4. Missing-value imputation reminder (preprocessing leakage prevention)

Run from inside Day_04/:
    python -m src.leakage_audit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.stats_and_splits import (
    compute_descriptive_stats,
    compute_distribution_analysis,
    compute_probabilities,
    split_dataset,
    summarize_splits,
)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent.parent / "Day_03" / "data" / "student_performance.csv"
DEFAULT_OUTPUT_DIR = Path("output")


def audit_duplicate_records(
    df: pd.DataFrame,
    id_col: str = "student_id",
) -> dict[str, Any]:
    """Distinguish exact duplicate rows from identical vs. conflicting duplicate IDs.

    Why this matters:
        - Identical duplicate IDs can usually be removed safely with ``drop_duplicates()``.
        - Conflicting duplicate IDs (same ID, different feature/target values) indicate
          data-entry errors or updates and require manual inspection before modeling.
    """
    if id_col not in df.columns:
        raise ValueError(f"Identifier column '{id_col}' not found in DataFrame.")

    exact_duplicate_rows = int(df.duplicated().sum())
    duplicate_id_rows = int(df[id_col].duplicated().sum())

    # Identify all entity IDs occurring more than once (ignoring missing IDs)
    non_null_ids = df[df[id_col].notna()]
    id_counts = non_null_ids[id_col].value_counts()
    repeated_ids = sorted(id_counts[id_counts > 1].index.tolist())

    identical_ids: list[Any] = []
    conflicting_ids: list[Any] = []
    for entity_id in repeated_ids:
        subset = non_null_ids[non_null_ids[id_col] == entity_id]
        # Comparing unique rows after drop_duplicates(keep='first') treats NaN == NaN safely
        if len(subset.drop_duplicates()) == 1:
            identical_ids.append(entity_id)
        else:
            conflicting_ids.append(entity_id)

    return {
        "id_column": id_col,
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_id_rows": duplicate_id_rows,
        "identical_duplicate_ids": identical_ids,
        "conflicting_duplicate_ids": conflicting_ids,
    }


def detect_duplicate_contamination(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str = "student_id",
) -> dict[str, Any]:
    """Count overlapping entity IDs across train, validation, and test splits."""
    train_ids = set(train_df[id_col].dropna())
    val_ids = set(val_df[id_col].dropna())
    test_ids = set(test_df[id_col].dropna())

    overlap_train_val = sorted(train_ids & val_ids)
    overlap_train_test = sorted(train_ids & test_ids)
    overlap_val_test = sorted(val_ids & test_ids)

    total_leaked = len(
        set(overlap_train_val) | set(overlap_train_test) | set(overlap_val_test)
    )
    return {
        "id_column": id_col,
        "train_val_overlap_ids": overlap_train_val,
        "train_test_overlap_ids": overlap_train_test,
        "val_test_overlap_ids": overlap_val_test,
        "total_leaked_ids": total_leaked,
        "has_cross_split_leakage": total_leaked > 0,
    }


def detect_target_leakage(
    df: pd.DataFrame,
    target_col: str = "passed",
    positive_label: str = "Yes",
    corr_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Flag numeric features suspiciously predictive of ``target_col``.

    Uses absolute point-biserial (Pearson) correlation against the binary target
    and checks whether a single threshold rule separates the target cleanly.
    """
    dedup = df.drop_duplicates().copy()
    binary_target = (dedup[target_col] == positive_label).astype(float)
    findings: list[dict[str, Any]] = []

    for col in dedup.select_dtypes(include="number").columns:
        valid = dedup[[col]].copy()
        valid["_target"] = binary_target
        valid = valid.dropna()
        if len(valid) < 5 or valid[col].nunique() < 2:
            continue

        corr = float(valid[col].corr(valid["_target"]))
        pos_min = float(valid.loc[valid["_target"] == 1.0, col].min())
        neg_max = float(valid.loc[valid["_target"] == 0.0, col].max())
        perfectly_separable = pos_min > neg_max

        if abs(corr) >= corr_threshold or perfectly_separable:
            reason = (
                "Perfectly separates target classes (direct target leakage!)"
                if perfectly_separable
                else f"Very high correlation with target (|r| >= {corr_threshold})"
            )
            findings.append(
                {
                    "feature": col,
                    "corr_with_target": round(corr, 4),
                    "perfectly_separable": bool(perfectly_separable),
                    "reason": reason,
                }
            )
    return findings


def run_dataset_audit(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    random_state: int = 42,
) -> tuple[dict[str, Any], Path, Path]:
    """Audit dataset quality, leakage risks, and valid vs. naive split strategies."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    raw_df = pd.read_csv(path)
    dedup_df = raw_df.drop_duplicates().copy()

    # Compare naive split (BEFORE dedupe) vs. valid split (AFTER dedupe)
    duplicate_audit = audit_duplicate_records(raw_df, id_col="student_id")
    naive_train, naive_val, naive_test = split_dataset(
        raw_df, stratify=True, random_state=random_state
    )
    naive_leakage = detect_duplicate_contamination(naive_train, naive_val, naive_test)

    valid_train, valid_val, valid_test = split_dataset(
        dedup_df, stratify=True, random_state=random_state
    )
    valid_leakage = detect_duplicate_contamination(valid_train, valid_val, valid_test)

    # Also test a second seed to show reproducibility note
    split_summary = summarize_splits(valid_train, valid_val, valid_test)
    target_leakage = detect_target_leakage(dedup_df)

    missing_cols = {
        col: int(cnt) for col, cnt in dedup_df.isna().sum().items() if cnt > 0
    }

    audit: dict[str, Any] = {
        "source_file": path.name,
        "random_state": random_state,
        "raw_rows": int(len(raw_df)),
        "exact_duplicate_rows": duplicate_audit["exact_duplicate_rows"],
        "duplicate_student_ids": duplicate_audit["duplicate_id_rows"],
        "duplicate_audit": duplicate_audit,
        "unique_rows": int(len(dedup_df)),
        "missing_values_after_dedupe": missing_cols,
        "final_score_stats": compute_descriptive_stats(dedup_df["final_score"]),
        "final_score_distribution": compute_distribution_analysis(dedup_df["final_score"]),
        "probabilities": compute_probabilities(dedup_df),
        "naive_split_leakage": naive_leakage,
        "valid_split_leakage": valid_leakage,
        "valid_split_summary": split_summary,
        "target_leakage_findings": target_leakage,
        "recommended_modeling_features": [
            col
            for col in dedup_df.columns
            if col not in {"student_id", "passed"}
            and col not in {f["feature"] for f in target_leakage}
        ],
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dataset_audit.json"
    md_path = out_dir / "dataset_audit.md"

    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    md_path.write_text(format_audit_markdown(audit), encoding="utf-8")
    return audit, json_path, md_path


def format_audit_markdown(audit: dict[str, Any]) -> str:
    """Format the dataset audit report as readable Markdown."""
    fs = audit["final_score_stats"]
    dist = audit["final_score_distribution"]
    dup_audit = audit["duplicate_audit"]
    naive_l = audit["naive_split_leakage"]
    valid_l = audit["valid_split_leakage"]

    lines = [
        "# Day 04 - Dataset Audit & Valid Splitting Strategy",
        "",
        "## 1. Dataset Overview",
        "",
        f"- **Source dataset:** `{audit['source_file']}`",
        f"- **Raw rows:** {audit['raw_rows']}",
        f"- **Exact duplicate rows:** {audit['exact_duplicate_rows']}",
        f"- **Duplicate `student_id` values:** {audit['duplicate_student_ids']}",
        f"- **Clean unique rows:** {audit['unique_rows']}",
        f"- **Random seed used:** `{audit['random_state']}`",
        "",
        "## 2. Core Statistics (`final_score`, deduplicated)",
        "",
        f"- **Mean:** {fs['mean']} | **Median:** {fs['median']}",
        f"- **Sample Variance (`ddof=1`):** {fs['variance_sample']} | **Sample Std:** {fs['std_sample']}",
        f"- **Population Variance (`ddof=0`):** {fs['variance_pop']} | **Population Std:** {fs['std_pop']}",
        "",
        "## 3. Distribution Analysis (`final_score`, deduplicated)",
        "",
        f"- **Skewness:** {dist['skewness']} ({dist['skewness_interpretation']})",
        f"- **Quartiles & IQR:** Q1 = {dist['q1']}, Q3 = {dist['q3']}, IQR = {dist['iqr']}",
        f"- **Tukey Outlier Fences:** lower = `{dist['lower_fence']}`, upper = `{dist['upper_fence']}`",
        f"- **IQR Outliers Detected:** {dist['outlier_count']} (`{dist['outliers']}`)",
        "",
        "| Score Bin | Count | Share % |",
        "| :--- | ---: | ---: |",
    ]
    for bucket in dist["frequency_distribution"]:
        lines.append(
            f"| `{bucket['range']}` | {bucket['count']} | {bucket['percentage']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Probability Fundamentals",
            "",
        ]
    )
    for key, val in audit["probabilities"].items():
        lines.append(f"- `{key}`: **{val}**")

    lines.extend(
        [
            "",
            "## 5. Duplicate Contamination Check (Naive vs. Valid Split)",
            "",
            f"- **Exact duplicate rows:** {dup_audit['exact_duplicate_rows']}",
            f"- **Duplicate `{dup_audit['id_column']}` rows:** {dup_audit['duplicate_id_rows']}",
            f"- **Identical duplicate IDs (safe to drop):** `{dup_audit['identical_duplicate_ids']}`",
            f"- **Conflicting duplicate IDs (manual review required):** `{dup_audit['conflicting_duplicate_ids']}`",
            f"- **Naive split (before deduplication):** `{naive_l['total_leaked_ids']}` leaked ID(s) across splits (`has_cross_split_leakage={naive_l['has_cross_split_leakage']}`)",
            f"  - train & val: `{naive_l['train_val_overlap_ids']}` | train & test: `{naive_l['train_test_overlap_ids']}` | val & test: `{naive_l['val_test_overlap_ids']}`",
            f"- **Valid split (after deduplication):** `{valid_l['total_leaked_ids']}` leaked ID(s) across splits (`has_cross_split_leakage={valid_l['has_cross_split_leakage']}`)",
            "",
            "## 6. Target Leakage Findings",
            "",
        ]
    )
    if audit["target_leakage_findings"]:
        for finding in audit["target_leakage_findings"]:
            lines.append(
                f"- **`{finding['feature']}`** (`corr = {finding['corr_with_target']}`): {finding['reason']}"
            )
    else:
        lines.append("- No direct target leakage detected.")

    lines.extend(
        [
            "",
            "## 7. Documented Valid Splitting Strategy (70% / 15% / 15%)",
            "",
            "1. **Deduplicate first** (remove exact duplicates and verify entity IDs do not overlap across splits).",
            "2. **Drop identifier & leaked columns** (`student_id`, and any target-leaking feature flagged above).",
            "3. **Use stratified splitting** on `passed` with a fixed `random_state` so class proportions match across train, validation, and test.",
            "4. **Fit preprocessing ONLY on the training split** (e.g., median imputation, scaling, encoding inside a Scikit-learn `Pipeline` — coming on Day 06!) to prevent preprocessing leakage.",
            "5. **Keep the test set locked** until final model evaluation.",
            "",
            "### Resulting Valid Split Breakdown",
            "",
            "| Split | Rows | Fraction | Positive (`Yes`) | Positive Rate |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, info in audit["valid_split_summary"].items():
        lines.append(
            f"| `{name}` | {info['rows']} | {info['fraction']:.2%} | "
            f"{info['positive_count']} | {info['positive_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "### Recommended Safe Modeling Features (for Days 05–10)",
            "",
            f"- `{', '.join(audit['recommended_modeling_features'])}`",
            "",
            "### Missing Values Requiring Train-Only Imputation",
            "",
        ]
    )
    for col, cnt in audit["missing_values_after_dedupe"].items():
        lines.append(f"- `{col}`: {cnt} missing value(s)")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the Day 04 dataset audit."""
    parser = argparse.ArgumentParser(
        prog="day04-leakage-audit",
        description="Audit a dataset for statistics, duplicates, target leakage, and valid splits.",
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default=str(DEFAULT_DATA_PATH),
        help="Path to CSV dataset (default: ../Day_03/data/student_performance.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write dataset_audit.json and dataset_audit.md.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success or 1 on error."""
    args = build_parser().parse_args(argv)
    try:
        audit, json_path, md_path = run_dataset_audit(
            data_path=args.data_path,
            output_dir=args.output_dir,
            random_state=args.seed,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== Day 04 Dataset Audit Complete ===")
    print(f"Raw / unique rows         : {audit['raw_rows']} / {audit['unique_rows']}")
    print(f"Naive split leaked IDs    : {audit['naive_split_leakage']['total_leaked_ids']}")
    print(f"Valid split leaked IDs    : {audit['valid_split_leakage']['total_leaked_ids']}")
    print(
        "Target leakage flagged    : "
        f"{[f['feature'] for f in audit['target_leakage_findings']]}"
    )
    print(f"Safe modeling features    : {audit['recommended_modeling_features']}")
    print(f"JSON audit saved          : {json_path}")
    print(f"Markdown audit saved      : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
