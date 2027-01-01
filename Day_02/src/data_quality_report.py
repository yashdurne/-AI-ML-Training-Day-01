"""Data Quality Report Generator CLI (Day 02 Practical Assignment).

Reads a CSV file using Pandas and generates a structured quality report in
both JSON and Markdown formats, covering:
- Row and column counts
- Exact duplicate rows and optional key-column duplicates
- Missing-value counts and percentages per column
- Column data types and unique-value counts
- Summary statistics for numerical columns
- Basic quality warnings (empty rows, constant columns, high missingness)

Run from inside Day_02/:
    python -m src.data_quality_report data/employees_raw.csv --key-column emp_id
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from pandas.errors import EmptyDataError

DEFAULT_INPUT = Path("data") / "employees_raw.csv"
DEFAULT_OUTPUT_DIR = Path("output")


def validate_csv_path(file_path: str | Path) -> Path:
    """Validate that the input path refers to an existing CSV file."""
    if not str(file_path).strip():
        raise ValueError("Input CSV path cannot be empty.")

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, but got a directory: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.name}")
    return path


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a Pandas DataFrame, returning empty DataFrame if empty."""
    path = validate_csv_path(file_path)
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def _numeric_summary(series: pd.Series) -> dict[str, float | None]:
    """Compute basic descriptive statistics for a numeric Pandas Series."""
    clean = series.dropna()
    if clean.empty:
        return {"min": None, "max": None, "mean": None, "median": None, "std": None}
    std_val = clean.std()
    return {
        "min": round(float(clean.min()), 2),
        "max": round(float(clean.max()), 2),
        "mean": round(float(clean.mean()), 2),
        "median": round(float(clean.median()), 2),
        "std": None if pd.isna(std_val) else round(float(std_val), 2),
    }


def generate_quality_report(
    df: pd.DataFrame,
    source_name: str,
    key_column: str | None = None,
) -> dict[str, Any]:
    """Build a structured data-quality report dictionary from a DataFrame."""
    row_count, col_count = df.shape

    if col_count == 0:
        return {
            "source_file": source_name,
            "row_count": 0,
            "column_count": 0,
            "exact_duplicate_rows": 0,
            "all_null_rows": 0,
            "key_column": key_column,
            "duplicate_key_values": 0,
            "columns": {},
            "warnings": ["Dataset is completely empty (0 columns, 0 rows)."],
        }

    if key_column is not None and key_column not in df.columns:
        raise ValueError(
            f"Key column '{key_column}' not found. Available columns: {list(df.columns)}"
        )

    exact_dupes = int(df.duplicated().sum())
    all_null_rows = int(df.isna().all(axis=1).sum())
    duplicate_keys = (
        int(df[key_column].duplicated().sum()) if key_column is not None else 0
    )

    warnings: list[str] = []
    if row_count == 0:
        warnings.append("Dataset contains headers only (0 data rows).")
    if exact_dupes > 0:
        warnings.append(f"Found {exact_dupes} exact duplicate row(s).")
    if key_column is not None and duplicate_keys > 0:
        warnings.append(
            f"Found {duplicate_keys} duplicate value(s) in key column '{key_column}'."
        )
    if all_null_rows > 0:
        warnings.append(f"Found {all_null_rows} completely empty row(s).")

    columns_report: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count) * 100, 2) if row_count else 0.0
        unique_count = int(series.nunique(dropna=True))

        col_info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_non_null": unique_count,
        }

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            col_info["numeric_stats"] = _numeric_summary(series)

        columns_report[col] = col_info

        if missing_count > 0:
            warnings.append(
                f"Column '{col}' has {missing_count} missing value(s) ({missing_pct}%)."
            )
        if row_count > 1 and unique_count == 1:
            warnings.append(
                f"Column '{col}' is constant (only 1 unique non-null value)."
            )

    return {
        "source_file": source_name,
        "row_count": row_count,
        "column_count": col_count,
        "exact_duplicate_rows": exact_dupes,
        "all_null_rows": all_null_rows,
        "key_column": key_column,
        "duplicate_key_values": duplicate_keys,
        "columns": columns_report,
        "warnings": warnings,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format a report dictionary into a readable Markdown summary."""
    lines = [
        "# Data Quality Report",
        "",
        f"- **Source file:** `{report['source_file']}`",
        f"- **Rows:** {report['row_count']}",
        f"- **Columns:** {report['column_count']}",
        f"- **Exact duplicate rows:** {report['exact_duplicate_rows']}",
        f"- **Completely empty rows:** {report['all_null_rows']}",
    ]
    if report["key_column"] is not None:
        lines.append(
            f"- **Duplicate `{report['key_column']}` values:** {report['duplicate_key_values']}"
        )

    if report["columns"]:
        lines.extend(
            [
                "",
                "## Column Summary",
                "",
                "| Column | Dtype | Missing | Missing % | Unique |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for col, info in report["columns"].items():
            lines.append(
                f"| `{col}` | `{info['dtype']}` | {info['missing_count']} | "
                f"{info['missing_pct']:.2f}% | {info['unique_non_null']} |"
            )

        numeric_cols = {
            col: info["numeric_stats"]
            for col, info in report["columns"].items()
            if "numeric_stats" in info
        }
        if numeric_cols:
            lines.extend(
                [
                    "",
                    "## Numeric Statistics",
                    "",
                    "| Column | Min | Median | Mean | Max | Std |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for col, stats in numeric_cols.items():
                lines.append(
                    f"| `{col}` | {stats['min']} | {stats['median']} | "
                    f"{stats['mean']} | {stats['max']} | {stats['std']} |"
                )

    lines.extend(["", "## Warnings"])
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("- None. No basic data-quality issues detected.")

    return "\n".join(lines) + "\n"


def save_report(
    report: dict[str, Any], output_dir: Path, stem: str = "data_quality_report"
) -> tuple[Path, Path]:
    """Write JSON and Markdown versions of the report to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="data-quality-report",
        description="Analyze a CSV file and generate JSON & Markdown data-quality reports.",
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to the input CSV file (default: data/employees_raw.csv).",
    )
    parser.add_argument(
        "--key-column",
        default=None,
        help="Optional identifier column to check for duplicate keys (e.g., emp_id).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where JSON and Markdown reports will be saved (default: output/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success or 1 on error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        df = load_csv(args.file_path)
        report = generate_quality_report(
            df, source_name=str(args.file_path), key_column=args.key_column
        )
        json_path, md_path = save_report(report, Path(args.output_dir))
    except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_markdown_report(report))
    print(f"Saved JSON report     : {json_path}")
    print(f"Saved Markdown report : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
