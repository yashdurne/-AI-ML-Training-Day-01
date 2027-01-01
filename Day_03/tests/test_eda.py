"""Automated pytest suite for Day 03 Exploratory Data Analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eda_analysis import (
    build_observations,
    compute_dataset_overview,
    load_dataset,
    main,
    run_eda,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "student_performance.csv"


def test_load_dataset_valid_and_invalid(tmp_path: Path) -> None:
    df = load_dataset(DATASET_PATH)
    assert df.shape == (62, 9)

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")
    with pytest.raises(IsADirectoryError):
        load_dataset(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        load_dataset("   ")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=".csv"):
        load_dataset(txt_file)


def test_compute_dataset_overview_stats_and_quality() -> None:
    df = load_dataset(DATASET_PATH)
    summary = compute_dataset_overview(df)

    assert summary["raw_rows"] == 62
    assert summary["duplicate_rows"] == 2
    assert summary["unique_rows"] == 60
    assert summary["total_missing_cells"] == 5
    assert summary["missing_counts"]["study_hours"] == 2
    assert sum(summary["class_counts"]["passed"].values()) == 60
    assert sum(summary["class_counts"]["department"].values()) == 60

    corr = summary["correlation_matrix"]
    for row in corr.values():
        for value in row.values():
            assert -1.0 <= value <= 1.0


def test_build_observations_returns_five_evidence_based_items() -> None:
    summary = compute_dataset_overview(load_dataset(DATASET_PATH))
    observations = build_observations(summary)

    assert len(observations) == 5
    assert all(len(item) > 40 for item in observations)
    assert any("causation" in item.lower() for item in observations)


def test_run_eda_creates_five_charts_and_reports(tmp_path: Path) -> None:
    summary, figures, json_path, md_path = run_eda(DATASET_PATH, tmp_path)

    assert summary["unique_rows"] == 60
    assert len(figures) == 5
    for fig in figures:
        assert fig.exists()
        assert fig.stat().st_size > 1000

    assert json_path.exists()
    assert md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["duplicate_rows"] == 2
    report_text = md_path.read_text(encoding="utf-8")
    assert "Five Evidence-Based Observations" in report_text
    assert "Correlation vs. Causation" in report_text


def test_cli_returns_zero_on_valid_and_one_on_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ok_code = main([str(DATASET_PATH), "--output-dir", str(tmp_path)])
    assert ok_code == 0
    assert "Day 03 EDA Complete" in capsys.readouterr().out

    err_code = main([str(tmp_path / "nope.csv")])
    assert err_code == 1
    assert "Error:" in capsys.readouterr().err
