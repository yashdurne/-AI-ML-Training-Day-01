"""Core CSV reading and row-counting utilities."""

from __future__ import annotations

import csv
from pathlib import Path


def validate_csv_path(file_path: str | Path) -> Path:
    """Validate that a given path points to an existing CSV file.

    Args:
        file_path: Relative or resolved path to the target CSV file.

    Returns:
        A validated ``pathlib.Path`` object.

    Raises:
        ValueError: If the path is empty or does not have a ``.csv`` extension.
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path points to a directory instead of a file.
    """
    if not str(file_path).strip():
        raise ValueError("File path cannot be empty.")

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise IsADirectoryError(f"Expected a file, but got a directory: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Invalid file type '{path.suffix or 'no extension'}'. Expected a .csv file.")

    return path


def _has_data(row: list[str]) -> bool:
    """Return True if a CSV row contains at least one non-whitespace cell."""
    return any(cell.strip() for cell in row)


def read_csv_summary(file_path: str | Path) -> tuple[list[str], int]:
    """Read a CSV file and return its header columns and data row count.

    The header row and completely blank rows are excluded from the count.

    Args:
        file_path: Path to the CSV file to analyze.

    Returns:
        A tuple of ``(headers, record_count)``. For an empty file, returns
        ``([], 0)``.

    Raises:
        ValueError: If the path is invalid, not a ``.csv`` file, or cannot be
            decoded as UTF-8.
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path points to a directory.
        csv.Error: If the file contains malformed CSV content.
    """
    path = validate_csv_path(file_path)

    try:
        # utf-8-sig handles standard UTF-8 as well as Excel-exported UTF-8 with BOM.
        with path.open(mode="r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.reader(csv_file)

            header: list[str] | None = None
            for row in reader:
                if _has_data(row):
                    header = [column.strip() for column in row]
                    break

            if header is None:
                return [], 0

            record_count = sum(1 for row in reader if _has_data(row))
            return header, record_count
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unable to decode '{path}' as UTF-8 text.") from exc


def get_csv_headers(file_path: str | Path) -> list[str]:
    """Return the header column names from a CSV file.

    Args:
        file_path: Path to the CSV file.

    Returns:
        List of stripped column names, or an empty list if the file is empty.
    """
    headers, _ = read_csv_summary(file_path)
    return headers


def count_csv_rows(file_path: str | Path) -> int:
    """Count the number of data records in a CSV file, excluding the header.

    Args:
        file_path: Path to the CSV file.

    Returns:
        Total number of non-empty data rows after the header.
    """
    _, record_count = read_csv_summary(file_path)
    return record_count
