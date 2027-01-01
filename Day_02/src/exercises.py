"""Day 02 NumPy and Pandas practice exercises (Exercises 1–5).

Run from inside Day_02/:
    python -m src.exercises
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def exercise_1_normalize_array(values: list[float]) -> np.ndarray:
    """Convert values to a NumPy array and apply min-max normalization to [0, 1].

    Edge cases:
        - Empty input returns an empty ``float64`` NumPy array.
        - Single-value or all-equal input returns an array of zeros to avoid
          division by zero.
        - Negative values are supported normally via min-max scaling.
    """
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        return arr

    minimum = arr.min()
    maximum = arr.max()

    if maximum == minimum:
        return np.zeros_like(arr)

    return (arr - minimum) / (maximum - minimum)


def exercise_2_filter_department(df: pd.DataFrame, department: str) -> pd.DataFrame:
    """Return employees in ``department`` sorted by ``salary`` descending.

    Does not modify the original DataFrame. Returns an empty DataFrame with the
    same columns when the department has no matching employees or when ``df`` is
    completely empty.

    Raises:
        ValueError: If ``df`` is non-empty (has columns) but lacks
            ``'department'`` or ``'salary'``.
    """
    if df.columns.empty:
        return df.copy()

    required_columns = {"department", "salary"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {sorted(missing_columns)}"
        )

    filtered = df.loc[df["department"] == department].copy()
    return filtered.sort_values(
        by="salary", ascending=False, na_position="last"
    ).reset_index(drop=True)


def exercise_3_missing_percentage(df: pd.DataFrame) -> pd.Series:
    """Return missing-value percentage (0–100) for every column in ``df``.

    Uses ``df.isna().mean() * 100``. For empty DataFrames:
        - 0 columns returns an empty ``float64`` Series.
        - Header-only DataFrame (0 rows, with columns) returns ``0.0`` per column.
    """
    if df.columns.empty:
        return pd.Series(dtype=float)

    percentages = (df.isna().mean() * 100).fillna(0.0).astype(float)
    return percentages


def exercise_4_top_city_by_avg_salary(df: pd.DataFrame) -> tuple[str, float]:
    """Return ``(city_name, average_salary)`` for the highest-paid city.

    Removes exact duplicate rows and ignores rows with missing ``city`` or
    ``salary`` values before computing per-city average salary.

    Raises:
        ValueError: If ``df`` is empty, lacks required columns (``'city'``,
            ``'salary'``), or has no valid rows left after cleaning.
    """
    if df.empty:
        raise ValueError("Cannot compute top city from an empty DataFrame.")

    required_columns = {"city", "salary"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required column(s): {sorted(missing_columns)}"
        )

    cleaned = df.drop_duplicates().copy()
    cleaned["salary"] = pd.to_numeric(cleaned["salary"], errors="coerce")
    cleaned = cleaned.dropna(subset=["city", "salary"])

    if cleaned.empty:
        raise ValueError(
            "No valid records with both 'city' and 'salary' remain after cleaning."
        )

    city_avg = cleaned.groupby("city")["salary"].mean()
    top_city = str(city_avg.idxmax())
    top_salary = float(city_avg.loc[top_city])
    return top_city, top_salary


def exercise_5_add_salary_band(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame with a ``salary_band`` column.

    Classification rules:
        - ``'Low'``: salary < 65000
        - ``'Mid'``: 65000 <= salary < 85000
        - ``'High'``: salary >= 85000
        - Missing/non-numeric salary: ``None`` (preserved as missing value)

    Does not modify the original DataFrame.

    Raises:
        ValueError: If ``df`` has columns but does not contain ``'salary'``.
    """
    result = df.copy()
    if result.columns.empty:
        result["salary_band"] = pd.Series(dtype="object")
        return result

    if "salary" not in result.columns:
        raise ValueError("Missing required column: 'salary'.")

    salary = pd.to_numeric(result["salary"], errors="coerce")
    conditions = [
        salary < 65000,
        (salary >= 65000) & (salary < 85000),
        salary >= 85000,
    ]
    choices = ["Low", "Mid", "High"]
    result["salary_band"] = np.select(conditions, choices, default=None)
    return result


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent.parent / "data" / "employees_raw.csv"
    sample_df = pd.read_csv(sample_path)

    print("Exercise 1 (normalize):", exercise_1_normalize_array([10, 20, 30, 40, 50]))
    print("\nExercise 2 (Engineering, sorted by salary desc):")
    print(
        exercise_2_filter_department(sample_df, "Engineering")[
            ["emp_id", "name", "department", "salary"]
        ].to_string(index=False)
    )
    print("\nExercise 3 (missing % per column):")
    print(exercise_3_missing_percentage(sample_df).round(2))
    print("\nExercise 4 (top city by avg salary):", exercise_4_top_city_by_avg_salary(sample_df))
    print("\nExercise 5 (salary bands sample):")
    print(
        exercise_5_add_salary_band(sample_df)[["name", "salary", "salary_band"]]
        .head(6)
        .to_string(index=False)
    )
