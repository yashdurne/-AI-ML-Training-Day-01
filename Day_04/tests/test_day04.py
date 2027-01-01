"""Automated pytest suite for Day 04 Statistics, Splits, and Leakage Audit."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.leakage_audit import (
    audit_duplicate_records,
    detect_duplicate_contamination,
    detect_target_leakage,
    main,
    run_dataset_audit,
)
from src.stats_and_splits import (
    compute_descriptive_stats,
    compute_distribution_analysis,
    compute_probabilities,
    split_dataset,
    summarize_splits,
)

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "Day_03" / "data" / "student_performance.csv"


def test_descriptive_stats_known_values_and_error() -> None:
    stats = compute_descriptive_stats([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert stats["count"] == 8
    assert stats["mean"] == pytest.approx(5.0)
    assert stats["median"] == pytest.approx(4.5)
    assert stats["variance_pop"] == pytest.approx(4.0)
    assert stats["std_pop"] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="At least 2"):
        compute_descriptive_stats([5.0])


def test_compute_probabilities_bounds() -> None:
    df = pd.read_csv(DATA_PATH)
    probs = compute_probabilities(df)

    assert probs["unique_students"] == 60
    assert probs["P(passed=Yes)"] + probs["P(passed=No)"] == pytest.approx(1.0)
    assert probs["P(passed=Yes | study_hours>=4)"] > probs["P(passed=Yes | study_hours<4)"]


def test_split_dataset_reproducible_and_validates_ratios() -> None:
    df = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    tr1, va1, te1 = split_dataset(df, stratify=True, random_state=42)
    tr2, va2, te2 = split_dataset(df, stratify=True, random_state=42)

    assert len(tr1) + len(va1) + len(te1) == len(df)
    assert list(tr1["student_id"]) == list(tr2["student_id"])
    assert list(va1["student_id"]) == list(va2["student_id"])
    assert list(te1["student_id"]) == list(te2["student_id"])

    summary = summarize_splits(tr1, va1, te1)
    assert summary["train"]["rows"] == 42
    assert summary["validation"]["rows"] == 9
    assert summary["test"]["rows"] == 9

    with pytest.raises(ValueError, match="sum to 1.0"):
        split_dataset(df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)


def test_duplicate_contamination_detected_and_prevented() -> None:
    df = pd.DataFrame(
        {
            "student_id": ["S1", "S1", "S2", "S3"],
            "score": [80, 80, 50, 70],
            "passed": ["Yes", "Yes", "No", "Yes"],
        }
    )
    leaked = detect_duplicate_contamination(
        df.iloc[[0, 2]], df.iloc[[3]], df.iloc[[1]]
    )
    assert leaked["total_leaked_ids"] == 1
    assert leaked["train_test_overlap_ids"] == ["S1"]

    clean = detect_duplicate_contamination(
        df.iloc[[0, 2]], df.iloc[[3]], df.iloc[[1]].drop_duplicates().iloc[:0]
    )
    assert clean["total_leaked_ids"] == 0


def test_detect_target_leakage_flags_final_score() -> None:
    df = pd.read_csv(DATA_PATH)
    findings = detect_target_leakage(df, target_col="passed")

    flagged_features = [f["feature"] for f in findings]
    assert "final_score" in flagged_features
    final_entry = next(f for f in findings if f["feature"] == "final_score")
    assert final_entry["perfectly_separable"] is True


def test_run_dataset_audit_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audit, json_path, md_path = run_dataset_audit(DATA_PATH, tmp_path, random_state=42)

    assert audit["raw_rows"] == 62
    assert audit["unique_rows"] == 60
    assert audit["valid_split_leakage"]["total_leaked_ids"] == 0
    assert audit["valid_split_leakage"]["has_cross_split_leakage"] is False
    assert audit["duplicate_audit"]["exact_duplicate_rows"] == 2
    assert audit["duplicate_audit"]["duplicate_id_rows"] == 2
    assert audit["duplicate_audit"]["conflicting_duplicate_ids"] == []
    assert len(audit["duplicate_audit"]["identical_duplicate_ids"]) == 2
    assert "final_score_distribution" in audit
    assert sum(b["count"] for b in audit["final_score_distribution"]["frequency_distribution"]) == 60
    assert "final_score" not in audit["recommended_modeling_features"]
    assert "student_id" not in audit["recommended_modeling_features"]
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["random_state"] == 42
    md_text = md_path.read_text(encoding="utf-8")
    assert "Distribution Analysis" in md_text
    assert "Valid Splitting Strategy" in md_text
    assert "Conflicting duplicate IDs" in md_text

    ok = main([str(DATA_PATH), "--output-dir", str(tmp_path), "--seed", "42"])
    assert ok == 0
    assert "Day 04 Dataset Audit Complete" in capsys.readouterr().out

    err = main([str(tmp_path / "missing.csv")])
    assert err == 1
    assert "Error:" in capsys.readouterr().err


def test_distribution_analysis_skewness_iqr_and_outliers() -> None:
    # Right-skewed sample with an obvious high outlier (150.0)
    values = [50.0, 52.0, 54.0, 55.0, 56.0, 58.0, 60.0, 62.0, 150.0]
    dist = compute_distribution_analysis(values, bins=5)

    assert dist["count"] == 9
    assert dist["skewness"] > 1.0
    assert dist["skewness_interpretation"] == "strongly right-skewed"
    assert dist["outlier_count"] == 1
    assert dist["outliers"] == [150.0]
    assert sum(b["count"] for b in dist["frequency_distribution"]) == 9
    assert sum(b["percentage"] for b in dist["frequency_distribution"]) == pytest.approx(100.0, abs=0.1)

    with pytest.raises(ValueError, match="At least 2"):
        compute_distribution_analysis([10.0])
    with pytest.raises(ValueError, match="bins"):
        compute_distribution_analysis(values, bins=0)


def test_audit_duplicate_records_identical_vs_conflicting() -> None:
    df = pd.DataFrame(
        {
            "student_id": ["S1", "S1", "S2", "S2", "S3"],
            "score": [70.0, 70.0, 60.0, 82.0, 75.0],
            "passed": ["Yes", "Yes", "No", "Yes", "Yes"],
        }
    )
    result = audit_duplicate_records(df, id_col="student_id")

    assert result["exact_duplicate_rows"] == 1
    assert result["duplicate_id_rows"] == 2
    assert result["identical_duplicate_ids"] == ["S1"]
    assert result["conflicting_duplicate_ids"] == ["S2"]

    with pytest.raises(ValueError, match="not found"):
        audit_duplicate_records(df, id_col="missing_id")


def test_valid_split_has_zero_cross_split_student_ids() -> None:
    dedup = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    tr, va, te = split_dataset(dedup, stratify=True, random_state=42)
    check = detect_duplicate_contamination(tr, va, te, id_col="student_id")

    assert check["has_cross_split_leakage"] is False
    assert check["total_leaked_ids"] == 0
    assert check["train_val_overlap_ids"] == []
    assert check["train_test_overlap_ids"] == []
    assert check["val_test_overlap_ids"] == []
