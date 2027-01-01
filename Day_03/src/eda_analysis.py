"""Exploratory Data Analysis (EDA) pipeline and Matplotlib chart generator.

Produces:
- Dataset overview, missing-value and duplicate audit
- Descriptive statistics (including median & IQR)
- Class-count analysis (`passed`, `department`)
- Numeric correlation matrix
- Five Matplotlib visualizations saved in ``output/figures/``
- Structured JSON summary and Markdown EDA report with evidence-based insights

Run from inside Day_03/:
    python -m src.eda_analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # Safe non-interactive backend for CLI/headless environments.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path("data") / "student_performance.csv"
DEFAULT_OUTPUT_DIR = Path("output")


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Validate and load a CSV dataset into a DataFrame."""
    path = Path(file_path)
    if not str(file_path).strip():
        raise ValueError("Dataset path cannot be empty.")
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, got a directory: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.name}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset '{path}' contains no rows.")
    return df


def compute_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect shape, missing values, duplicates, and deduplicated class counts."""
    raw_rows, col_count = df.shape
    duplicate_rows = int(df.duplicated().sum())
    dedup = df.drop_duplicates().copy()

    missing_counts = {
        col: int(count) for col, count in df.isna().sum().items()
    }
    missing_pct = {
        col: round(float(pct), 2) for col, pct in (df.isna().mean() * 100).items()
    }

    numeric_cols = dedup.select_dtypes(include="number").columns.tolist()
    descriptive: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        series = dedup[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        descriptive[col] = {
            "count": int(series.count()),
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "std": round(float(series.std()), 2),
            "min": round(float(series.min()), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(q3 - q1, 2),
            "max": round(float(series.max()), 2),
        }

    class_counts: dict[str, dict[str, int]] = {}
    for cat_col in ["passed", "department"]:
        if cat_col in dedup.columns:
            class_counts[cat_col] = {
                str(k): int(v) for k, v in dedup[cat_col].value_counts().items()
            }

    corr_matrix = dedup[numeric_cols].corr().round(3)
    corr_dict = {
        col: {other: float(corr_matrix.loc[col, other]) for other in numeric_cols}
        for col in numeric_cols
    }

    return {
        "raw_rows": raw_rows,
        "column_count": col_count,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "duplicate_rows": duplicate_rows,
        "unique_rows": int(len(dedup)),
        "missing_counts": missing_counts,
        "missing_pct": missing_pct,
        "total_missing_cells": int(sum(missing_counts.values())),
        "descriptive_stats": descriptive,
        "class_counts": class_counts,
        "correlation_matrix": corr_dict,
    }


def generate_visualizations(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Create five Matplotlib EDA charts and return their file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    dedup = df.drop_duplicates().copy()
    saved_paths: list[Path] = []

    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Histogram — distribution of final_score with mean & median
    fig, ax = plt.subplots(figsize=(8, 5))
    scores = dedup["final_score"].dropna()
    ax.hist(scores, bins=12, color="#3b82f6", edgecolor="white", alpha=0.85)
    mean_val = float(scores.mean())
    median_val = float(scores.median())
    ax.axvline(mean_val, color="#ef4444", linestyle="--", linewidth=2, label=f"Mean ({mean_val:.1f})")
    ax.axvline(median_val, color="#10b981", linestyle="-.", linewidth=2, label=f"Median ({median_val:.1f})")
    ax.axvline(65.0, color="#111827", linestyle=":", linewidth=1.8, label="Pass threshold (65.0)")
    ax.set_title("Distribution of Final Exam Scores (n = 60 unique students)")
    ax.set_xlabel("Final Score")
    ax.set_ylabel("Number of Students")
    ax.legend()
    fig.tight_layout()
    p1 = figures_dir / "01_final_score_histogram.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Bar charts — class counts (passed & department)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    pass_counts = dedup["passed"].value_counts()
    axes[0].bar(pass_counts.index, pass_counts.values, color=["#ef4444", "#10b981"], edgecolor="white")
    axes[0].set_title("Pass vs. Fail Class Counts")
    axes[0].set_xlabel("Passed (score >= 65)")
    axes[0].set_ylabel("Students")
    for idx, val in enumerate(pass_counts.values):
        axes[0].text(idx, val + 0.6, str(val), ha="center", fontweight="bold")

    dept_counts = dedup["department"].value_counts()
    axes[1].bar(dept_counts.index, dept_counts.values, color="#6366f1", edgecolor="white")
    axes[1].set_title("Students by Department")
    axes[1].set_xlabel("Department")
    axes[1].set_ylabel("Students")
    for idx, val in enumerate(dept_counts.values):
        axes[1].text(idx, val + 0.4, str(val), ha="center", fontweight="bold")

    fig.tight_layout()
    p2 = figures_dir / "02_department_and_pass_counts.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Scatter plot — study_hours vs final_score colored by pass status
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = dedup.dropna(subset=["study_hours", "final_score"])
    for label, color in [("Yes", "#10b981"), ("No", "#ef4444")]:
        subset = plot_df[plot_df["passed"] == label]
        ax.scatter(
            subset["study_hours"],
            subset["final_score"],
            c=color,
            label=f"Passed: {label} (n={len(subset)})",
            alpha=0.85,
            edgecolors="white",
            s=65,
        )
    # Add simple linear trend line to visualize correlation direction
    slope, intercept = np.polyfit(plot_df["study_hours"], plot_df["final_score"], 1)
    xs = np.linspace(plot_df["study_hours"].min(), plot_df["study_hours"].max(), 50)
    ax.plot(xs, slope * xs + intercept, color="#1f2937", linestyle="--", linewidth=1.6, label="Linear trend")
    ax.set_title("Study Hours vs. Final Score (Colored by Pass Status)")
    ax.set_xlabel("Daily Study Hours")
    ax.set_ylabel("Final Score")
    ax.legend()
    fig.tight_layout()
    p3 = figures_dir / "03_study_hours_vs_final_score.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation heatmap (pure Matplotlib)
    numeric_cols = dedup.select_dtypes(include="number").columns.tolist()
    corr = dedup[numeric_cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=30, ha="right")
    ax.set_yticklabels(numeric_cols)
    for row in range(len(numeric_cols)):
        for col in range(len(numeric_cols)):
            ax.text(
                col,
                row,
                f"{corr[row, col]:.2f}",
                ha="center",
                va="center",
                color="black" if abs(corr[row, col]) < 0.65 else "white",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation (r)")
    ax.set_title("Numeric Feature Correlation Matrix")
    fig.tight_layout()
    p4 = figures_dir / "04_correlation_heatmap.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Line chart — average final_score by number of practice tests completed
    fig, ax = plt.subplots(figsize=(8, 4.8))
    by_tests = (
        dedup.groupby("practice_tests", as_index=False)["final_score"]
        .agg(avg_score="mean", student_count="count")
        .sort_values("practice_tests")
    )
    ax.plot(
        by_tests["practice_tests"],
        by_tests["avg_score"],
        marker="o",
        linewidth=2.2,
        color="#2563eb",
    )
    for _, row in by_tests.iterrows():
        ax.annotate(
            f"{row['avg_score']:.1f}\n(n={int(row['student_count'])})",
            (row["practice_tests"], row["avg_score"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Average Final Score by Number of Practice Tests Completed")
    ax.set_xlabel("Practice Tests Completed")
    ax.set_ylabel("Average Final Score")
    ax.set_ylim(min(by_tests["avg_score"]) - 8, max(by_tests["avg_score"]) + 12)
    fig.tight_layout()
    p5 = figures_dir / "05_avg_score_by_practice_tests.png"
    fig.savefig(p5)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


def build_observations(summary: dict[str, Any]) -> list[str]:
    """Generate five evidence-based observations directly from computed EDA stats."""
    corr_final = summary["correlation_matrix"]["final_score"]
    score_stats = summary["descriptive_stats"]["final_score"]
    pass_counts = summary["class_counts"].get("passed", {})
    dept_counts = summary["class_counts"].get("department", {})
    smallest_dept = min(dept_counts, key=dept_counts.get)
    largest_dept = max(dept_counts, key=dept_counts.get)

    return [
        (
            f"**Data quality issues require cleaning before modeling:** Raw file has "
            f"{summary['raw_rows']} rows with **{summary['duplicate_rows']} exact duplicate row(s)** "
            f"({summary['unique_rows']} unique students) and **{summary['total_missing_cells']} missing cell(s)** "
            f"across columns (highest: `study_hours` with {summary['missing_counts']['study_hours']} missing)."
        ),
        (
            f"**Score distribution is slightly right-skewed around the pass cutoff:** "
            f"`final_score` spans `{score_stats['min']}` to `{score_stats['max']}` with mean "
            f"`{score_stats['mean']}` above median `{score_stats['median']}` (IQR: `{score_stats['iqr']}`). "
            f"Pass outcome counts are nearly balanced (`No`: {pass_counts.get('No', 0)}, `Yes`: {pass_counts.get('Yes', 0)})."
        ),
        (
            f"**Study hours show the strongest linear association with final score:** "
            f"`study_hours` has Pearson `r = {corr_final['study_hours']:.3f}` with `final_score`, "
            f"followed by `practice_tests` (`r = {corr_final['practice_tests']:.3f}`) and "
            f"`attendance_pct` (`r = {corr_final['attendance_pct']:.3f}`)."
        ),
        (
            f"**Weak correlations should not be over-interpreted:** `sleep_hours` "
            f"(`r = {corr_final['sleep_hours']:.3f}`) and `previous_score` "
            f"(`r = {corr_final['previous_score']:.3f}`) show weak linear relationships with `final_score` "
            f"in this sample — correlation does **not** prove causation, and confounding variables (such as motivation) matter."
        ),
        (
            f"**Department representation is uneven:** `{largest_dept}` has {dept_counts[largest_dept]} "
            f"unique students while `{smallest_dept}` has only {dept_counts[smallest_dept]}. "
            f"Evaluating model metrics per department later will be important so small groups are not masked by overall accuracy."
        ),
    ]


def format_markdown_report(summary: dict[str, Any], figure_paths: list[Path]) -> str:
    """Format the EDA report as Markdown with tables, chart links, and observations."""
    observations = build_observations(summary)
    lines = [
        "# Day 03 — Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        "",
        f"- **Raw rows:** {summary['raw_rows']}",
        f"- **Unique rows (after dropping exact duplicates):** {summary['unique_rows']}",
        f"- **Exact duplicate rows:** {summary['duplicate_rows']}",
        f"- **Columns:** {summary['column_count']} (`{', '.join(summary['columns'])}`)",
        f"- **Total missing cells:** {summary['total_missing_cells']}",
        "",
        "## 2. Missing Values & Data Types",
        "",
        "| Column | Dtype | Missing Count | Missing % |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for col in summary["columns"]:
        lines.append(
            f"| `{col}` | `{summary['dtypes'][col]}` | "
            f"{summary['missing_counts'][col]} | {summary['missing_pct'][col]:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Descriptive Statistics (Deduplicated Data)",
            "",
            "| Feature | Count | Min | Q1 | Median | Mean | Q3 | Max | Std | IQR |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col, stats in summary["descriptive_stats"].items():
        lines.append(
            f"| `{col}` | {stats['count']} | {stats['min']} | {stats['q1']} | "
            f"{stats['median']} | {stats['mean']} | {stats['q3']} | {stats['max']} | "
            f"{stats['std']} | {stats['iqr']} |"
        )

    lines.extend(["", "## 4. Visualizations", ""])
    for fig_path in figure_paths:
        lines.append(f"- `{fig_path.as_posix()}`")

    lines.extend(["", "## 5. Five Evidence-Based Observations", ""])
    for idx, obs in enumerate(observations, start=1):
        lines.append(f"{idx}. {obs}")

    lines.extend(
        [
            "",
            "> **Reminder — Correlation vs. Causation:** High Pearson correlation means two variables move together in this dataset; it does **not** prove one directly causes the other. Always check for confounders (e.g., overall study discipline affects both attendance and practice tests).",
            "",
        ]
    )
    return "\n".join(lines)


def run_eda(
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], list[Path], Path, Path]:
    """Run the full EDA pipeline and write JSON, Markdown, and PNG artifacts."""
    df = load_dataset(data_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_dataset_overview(df)
    figures = generate_visualizations(df, out_dir / "figures")

    json_path = out_dir / "eda_summary.json"
    md_path = out_dir / "eda_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown_report(summary, figures), encoding="utf-8")
    return summary, figures, json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for running EDA."""
    parser = argparse.ArgumentParser(
        prog="day03-eda",
        description="Run Exploratory Data Analysis and generate Matplotlib charts.",
    )
    parser.add_argument(
        "data_path",
        nargs="?",
        default=str(DEFAULT_DATA_PATH),
        help="Path to the CSV dataset (default: data/student_performance.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to save reports and charts (default: output/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success or 1 on error."""
    args = build_parser().parse_args(argv)
    try:
        summary, figures, json_path, md_path = run_eda(args.data_path, args.output_dir)
    except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("=== Day 03 EDA Complete ===")
    print(f"Rows (raw / unique) : {summary['raw_rows']} / {summary['unique_rows']}")
    print(f"Exact duplicates    : {summary['duplicate_rows']}")
    print(f"Missing cells       : {summary['total_missing_cells']}")
    print(f"Charts generated    : {len(figures)}")
    print(f"JSON summary        : {json_path}")
    print(f"Markdown report     : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
