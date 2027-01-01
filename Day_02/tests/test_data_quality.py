"""Automated pytest suite for Day 02 Data Quality Report Generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_quality_report import (
    format_markdown_report,
    generate_quality_report,
    load_csv,
    main,
    validate_csv_path,
)
from src.exercises import (
    exercise_1_normalize_array,
    exercise_2_filter_department,
    exercise_3_missing_percentage,
    exercise_4_top_city_by_avg_salary,
    exercise_5_add_salary_band,
)
from src.numpy_pandas_basics import demonstrate_pandas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMPLOYEES_CSV = PROJECT_ROOT / "data" / "employees_raw.csv"
DEPARTMENTS_CSV = PROJECT_ROOT / "data" / "departments.csv"


def test_employees_raw_report_counts_issues() -> None:
    df = load_csv(EMPLOYEES_CSV)
    report = generate_quality_report(df, source_name="employees_raw.csv", key_column="emp_id")

    assert report["row_count"] == 20
    assert report["column_count"] == 8
    assert report["exact_duplicate_rows"] == 1
    assert report["duplicate_key_values"] == 1
    assert report["columns"]["age"]["missing_count"] == 2
    assert report["columns"]["salary"]["missing_count"] == 1
    assert report["columns"]["city"]["missing_count"] == 1
    assert report["columns"]["performance_score"]["missing_count"] == 1
    assert report["columns"]["salary"]["numeric_stats"]["mean"] is not None
    assert len(report["warnings"]) >= 5


def test_clean_dataframe_has_no_warnings() -> None:
    df = pd.DataFrame({"id": [1, 2, 3], "score": [10.0, 20.0, 30.0]})
    report = generate_quality_report(df, source_name="clean.csv", key_column="id")

    assert report["exact_duplicate_rows"] == 0
    assert report["duplicate_key_values"] == 0
    assert report["warnings"] == []


def test_empty_csv_returns_empty_report(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")

    df = load_csv(empty_file)
    report = generate_quality_report(df, source_name=empty_file.name)

    assert report["row_count"] == 0
    assert report["column_count"] == 0
    assert any("empty" in warning.lower() for warning in report["warnings"])


def test_header_only_csv_warns_zero_rows(tmp_path: Path) -> None:
    header_only = tmp_path / "header_only.csv"
    header_only.write_text("id,name\n", encoding="utf-8")

    df = load_csv(header_only)
    report = generate_quality_report(df, source_name=header_only.name)

    assert report["row_count"] == 0
    assert report["column_count"] == 2
    assert any("headers only" in warning.lower() for warning in report["warnings"])


def test_constant_column_triggers_warning() -> None:
    df = pd.DataFrame({"id": [1, 2, 3], "country": ["India", "India", "India"]})
    report = generate_quality_report(df, source_name="const.csv")

    assert any("constant" in warning.lower() for warning in report["warnings"])


def test_invalid_key_column_raises_value_error() -> None:
    df = pd.DataFrame({"id": [1, 2], "val": [3, 4]})
    with pytest.raises(ValueError, match="not found"):
        generate_quality_report(df, source_name="sample.csv", key_column="missing_col")


def test_validate_csv_path_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_csv_path("   ")
    with pytest.raises(FileNotFoundError):
        validate_csv_path(tmp_path / "nope.csv")
    with pytest.raises(IsADirectoryError):
        validate_csv_path(tmp_path)
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=".csv"):
        validate_csv_path(txt_file)


def test_cli_generates_json_and_markdown_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [str(EMPLOYEES_CSV), "--key-column", "emp_id", "--output-dir", str(tmp_path)]
    )
    assert exit_code == 0

    json_file = tmp_path / "data_quality_report.json"
    md_file = tmp_path / "data_quality_report.md"
    assert json_file.exists()
    assert md_file.exists()

    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["row_count"] == 20
    assert "Data Quality Report" in md_file.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert "Saved JSON report" in captured.out


def test_cli_returns_nonzero_for_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main([str(tmp_path / "missing.csv")])
    assert exit_code == 1
    assert "Error:" in capsys.readouterr().err


def test_format_markdown_includes_numeric_table() -> None:
    df = pd.DataFrame({"age": [20, 30, 40]})
    md = format_markdown_report(generate_quality_report(df, source_name="nums.csv"))
    assert "## Numeric Statistics" in md
    assert "`age`" in md


def test_demonstrate_pandas_exports_enriched_csv(tmp_path: Path) -> None:
    exported = demonstrate_pandas(
        employees_path=EMPLOYEES_CSV,
        departments_path=DEPARTMENTS_CSV,
        export_dir=tmp_path,
    )
    assert exported.exists()
    result_df = pd.read_csv(exported)
    assert len(result_df) == 19  # 20 raw rows minus 1 exact duplicate
    assert "department_head" in result_df.columns
    assert int(result_df.isna().sum().sum()) == 0


def test_exercise_1_normalize_standard_values() -> None:
    result = exercise_1_normalize_array([10, 20, 30, 40, 50])
    np.testing.assert_allclose(result, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64


def test_exercise_1_normalize_equal_values() -> None:
    result = exercise_1_normalize_array([5, 5, 5])
    np.testing.assert_allclose(result, np.array([0.0, 0.0, 0.0]))


def test_exercise_1_normalize_single_value() -> None:
    result = exercise_1_normalize_array([42])
    np.testing.assert_allclose(result, np.array([0.0]))


def test_exercise_1_normalize_empty_input() -> None:
    result = exercise_1_normalize_array([])
    assert isinstance(result, np.ndarray)
    assert result.size == 0
    assert result.dtype == np.float64


def test_exercise_1_normalize_negative_values() -> None:
    result = exercise_1_normalize_array([-10, 0, 10])
    np.testing.assert_allclose(result, np.array([0.0, 0.5, 1.0]))


def test_exercise_2_filter_department_sorts_desc_and_preserves_original() -> None:
    df = pd.DataFrame(
        {
            "name": ["A", "B", "C", "D"],
            "department": ["Engineering", "Marketing", "Engineering", "Engineering"],
            "salary": [65000.0, 70000.0, 92000.0, np.nan],
        }
    )
    original_snapshot = df.copy()

    result = exercise_2_filter_department(df, "Engineering")

    assert len(result) == 3
    assert list(result["name"]) == ["C", "A", "D"]
    assert pd.isna(result.iloc[-1]["salary"])
    pd.testing.assert_frame_equal(df, original_snapshot)


def test_exercise_2_filter_department_no_matches_returns_empty() -> None:
    df = pd.DataFrame({"name": ["A"], "department": ["Engineering"], "salary": [65000.0]})
    result = exercise_2_filter_department(df, "Legal")

    assert result.empty
    assert list(result.columns) == ["name", "department", "salary"]


def test_exercise_2_filter_department_empty_and_missing_columns() -> None:
    empty_result = exercise_2_filter_department(pd.DataFrame(), "Engineering")
    assert empty_result.empty

    with pytest.raises(ValueError, match="Missing required column"):
        exercise_2_filter_department(pd.DataFrame({"name": ["A"]}), "Engineering")


def test_exercise_3_missing_percentage_standard() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0, np.nan],
            "b": [1.0, 2.0, 3.0, 4.0],
            "c": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    result = exercise_3_missing_percentage(df)

    assert isinstance(result, pd.Series)
    assert result["a"] == pytest.approx(50.0)
    assert result["b"] == pytest.approx(0.0)
    assert result["c"] == pytest.approx(100.0)


def test_exercise_3_missing_percentage_empty_dataframes() -> None:
    empty_no_cols = exercise_3_missing_percentage(pd.DataFrame())
    assert isinstance(empty_no_cols, pd.Series)
    assert empty_no_cols.empty

    header_only = exercise_3_missing_percentage(pd.DataFrame(columns=["x", "y"]))
    assert isinstance(header_only, pd.Series)
    assert header_only["x"] == 0.0
    assert header_only["y"] == 0.0


def test_exercise_3_missing_percentage_on_employees_raw() -> None:
    df = load_csv(EMPLOYEES_CSV)
    result = exercise_3_missing_percentage(df)

    assert result["age"] == pytest.approx(10.0)
    assert result["salary"] == pytest.approx(5.0)
    assert result["emp_id"] == pytest.approx(0.0)


def test_exercise_4_top_city_drops_duplicates_and_missing_values() -> None:
    # Without deduplication, Pune mean would be (50000 + 100000 + 100000) / 3 = 83333.33
    # (beating Mumbai's 80000). With deduplication, Pune mean is (50000 + 100000) / 2 = 75000.
    df = pd.DataFrame(
        {
            "emp_id": [1, 2, 2, 3, 4],
            "city": ["Pune", "Pune", "Pune", None, "Mumbai"],
            "salary": [50000.0, 100000.0, 100000.0, 200000.0, 80000.0],
        }
    )
    city, avg_salary = exercise_4_top_city_by_avg_salary(df)

    assert isinstance(city, str)
    assert isinstance(avg_salary, float)
    assert city == "Mumbai"
    assert avg_salary == pytest.approx(80000.0)


def test_exercise_4_top_city_on_employees_raw() -> None:
    df = load_csv(EMPLOYEES_CSV)
    city, avg_salary = exercise_4_top_city_by_avg_salary(df)

    # Ahmedabad has Karan Mehta (91000) as the highest single-city mean
    assert city == "Ahmedabad"
    assert avg_salary == pytest.approx(91000.0)


def test_exercise_4_top_city_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        exercise_4_top_city_by_avg_salary(pd.DataFrame())

    with pytest.raises(ValueError, match="Missing required column"):
        exercise_4_top_city_by_avg_salary(pd.DataFrame({"city": ["Pune"]}))

    all_missing = pd.DataFrame({"city": [None, "Pune"], "salary": [70000.0, np.nan]})
    with pytest.raises(ValueError, match="No valid records"):
        exercise_4_top_city_by_avg_salary(all_missing)


def test_exercise_5_salary_band_boundaries_missing_and_immutability() -> None:
    df = pd.DataFrame(
        {
            "name": ["LowEdge", "MidLow", "MidHigh", "HighEdge", "Missing", "Negative"],
            "salary": [64999.99, 65000.0, 84999.99, 85000.0, np.nan, -100.0],
        }
    )
    original_snapshot = df.copy()

    result = exercise_5_add_salary_band(df)

    assert "salary_band" in result.columns
    assert "salary_band" not in df.columns
    pd.testing.assert_frame_equal(df, original_snapshot)
    assert list(result["salary_band"].iloc[:4]) == ["Low", "Mid", "Mid", "High"]
    assert pd.isna(result["salary_band"].iloc[4])
    assert result["salary_band"].iloc[5] == "Low"


def test_exercise_5_salary_band_empty_and_missing_column() -> None:
    empty_result = exercise_5_add_salary_band(pd.DataFrame())
    assert "salary_band" in empty_result.columns
    assert empty_result.empty

    with pytest.raises(ValueError, match="salary"):
        exercise_5_add_salary_band(pd.DataFrame({"name": ["A"]}))
