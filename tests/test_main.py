"""Unit tests for the CSV Row Counter CLI Application."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.calculator import (
    count_csv_rows,
    get_csv_headers,
    read_csv_summary,
    validate_csv_path,
)
from src.main import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample.csv"


class TestCsvCalculator(unittest.TestCase):
    """Tests for CSV validation, header extraction, and row counting."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self._temp_dir.name)

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def _create_file(self, filename: str, content: str, encoding: str = "utf-8") -> Path:
        file_path = self.temp_dir / filename
        file_path.write_text(content, encoding=encoding)
        return file_path

    def test_sample_csv_row_count(self) -> None:
        self.assertEqual(count_csv_rows(SAMPLE_CSV), 12)

    def test_sample_csv_headers(self) -> None:
        self.assertEqual(get_csv_headers(SAMPLE_CSV), ["Name", "Age", "City", "Salary"])

    def test_read_csv_summary_skips_blank_lines(self) -> None:
        csv_path = self._create_file(
            "blanks.csv",
            "\nName,Age,City,Salary\nAsha,25,Pune,50000\n   ,  ,  , \n\nRavi,30,Delhi,60000\n\n",
        )
        headers, count = read_csv_summary(csv_path)
        self.assertEqual(headers, ["Name", "Age", "City", "Salary"])
        self.assertEqual(count, 2)

    def test_empty_file_returns_zero_rows(self) -> None:
        csv_path = self._create_file("empty.csv", "")
        self.assertEqual(read_csv_summary(csv_path), ([], 0))
        self.assertEqual(count_csv_rows(csv_path), 0)

    def test_whitespace_only_file_returns_zero_rows(self) -> None:
        csv_path = self._create_file("whitespace.csv", "   \n\n\t \n")
        self.assertEqual(read_csv_summary(csv_path), ([], 0))

    def test_header_only_file_returns_zero_rows(self) -> None:
        csv_path = self._create_file("header_only.csv", "Name,Age,City,Salary\n")
        self.assertEqual(read_csv_summary(csv_path), (["Name", "Age", "City", "Salary"], 0))
        self.assertEqual(count_csv_rows(csv_path), 0)

    def test_utf8_bom_file_is_supported(self) -> None:
        csv_path = self._create_file(
            "bom.csv",
            "Name,Age,City,Salary\nMaya,27,Mumbai,64000\n",
            encoding="utf-8-sig",
        )
        headers, count = read_csv_summary(csv_path)
        self.assertEqual(headers, ["Name", "Age", "City", "Salary"])
        self.assertEqual(count, 1)

    def test_missing_file_raises_file_not_found(self) -> None:
        missing_path = self.temp_dir / "does_not_exist.csv"
        with self.assertRaises(FileNotFoundError):
            validate_csv_path(missing_path)

    def test_directory_path_raises_is_a_directory(self) -> None:
        with self.assertRaises(IsADirectoryError):
            validate_csv_path(self.temp_dir)

    def test_empty_path_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_csv_path("   ")

    def test_non_csv_extension_raises_value_error(self) -> None:
        txt_path = self._create_file("notes.txt", "hello world")
        with self.assertRaises(ValueError):
            validate_csv_path(txt_path)

    def test_invalid_utf8_raises_value_error(self) -> None:
        bad_path = self.temp_dir / "bad.csv"
        bad_path.write_bytes(b"\xff\xfe\x00\x00invalid")
        with self.assertRaises(ValueError):
            count_csv_rows(bad_path)


class TestCliMain(unittest.TestCase):
    """Tests for the CLI entry point."""

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self._temp_dir.name)

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_cli_reports_sample_csv_count(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([str(SAMPLE_CSV)])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Records : 12", output)
        self.assertIn("Name, Age, City, Salary (4)", output)

    def test_cli_handles_empty_csv(self) -> None:
        empty_path = self.temp_dir / "empty.csv"
        empty_path.write_text("", encoding="utf-8")

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([str(empty_path)])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Empty file", output)
        self.assertIn("Records : 0", output)

    def test_cli_handles_header_only_csv(self) -> None:
        header_only = self.temp_dir / "header_only.csv"
        header_only.write_text("Name,Age,City,Salary\n", encoding="utf-8")

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([str(header_only)])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Records : 0", output)
        self.assertIn("no data records", output)

    def test_cli_handles_missing_file(self) -> None:
        missing_path = self.temp_dir / "missing.csv"
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = main([str(missing_path)])
        self.assertEqual(exit_code, 1)
        self.assertIn("File not found", stderr.getvalue())

    def test_cli_handles_empty_argument(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = main([""])
        self.assertEqual(exit_code, 1)
        self.assertIn("cannot be empty", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
