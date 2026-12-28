"""Command-line entry point for the CSV Row Counter application."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Sequence

from src.calculator import read_csv_summary

DEFAULT_CSV_PATH = Path("data") / "sample.csv"


def build_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="csv-row-counter",
        description="Count data records in a CSV file (excluding the header row).",
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=str(DEFAULT_CSV_PATH),
        help="Path to the CSV file (default: data/sample.csv).",
    )
    return parser


def format_report(file_path: Path, headers: list[str], record_count: int) -> str:
    """Format a clear, readable summary for CLI output."""
    lines = [
        "=== CSV Row Counter Report ===",
        f"File    : {file_path}",
    ]

    if not headers:
        lines.extend(
            [
                "Status  : Empty file (no header or records found)",
                "Records : 0",
            ]
        )
    else:
        lines.extend(
            [
                f"Columns : {', '.join(headers)} ({len(headers)})",
                f"Records : {record_count}",
            ]
        )
        if record_count == 0:
            lines.append("Note    : Header found, but the file contains no data records.")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CSV Row Counter CLI and return an exit status code.

    Args:
        argv: Optional sequence of CLI arguments (defaults to ``sys.argv[1:]``).

    Returns:
        ``0`` on success, ``1`` on validation or processing error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    raw_path = args.file_path

    try:
        headers, record_count = read_csv_summary(raw_path)
    except (FileNotFoundError, IsADirectoryError, ValueError, csv.Error, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_report(Path(raw_path), headers, record_count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
