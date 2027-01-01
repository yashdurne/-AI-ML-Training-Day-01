"""Hands-on walkthrough of Day 02 NumPy and Pandas fundamentals.

Run from inside Day_02/:
    python -m src.numpy_pandas_basics
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")


def demonstrate_numpy() -> None:
    """Demonstrate NumPy arrays, dimensions, shapes, indexing, slicing, and math."""
    print("=== 1. NUMPY FUNDAMENTALS ===")

    # 1D array (vector): like a typed, fast numerical list
    salaries = np.array([54000, 65000, 78000, 91000], dtype=np.float64)
    print(f"1D array salaries : {salaries}")
    print(f"ndim={salaries.ndim}, shape={salaries.shape}, dtype={salaries.dtype}")

    # 2D array (matrix): rows represent samples, columns represent features
    matrix = np.array(
        [
            [26, 3.0, 65000],
            [29, 5.0, 78000],
            [24, 2.0, 54000],
        ],
        dtype=np.float64,
    )
    print(f"\n2D matrix:\n{matrix}")
    print(f"ndim={matrix.ndim}, shape={matrix.shape}")

    # Indexing & slicing: [row, col]
    print(f"First row (sample 0)     : {matrix[0]}")
    print(f"Second column (years_exp): {matrix[:, 1]}")
    print(f"Top-right cell           : {matrix[0, 2]}")
    print(f"First 2 rows, first 2 cols:\n{matrix[:2, :2]}")

    # Vectorized math operations (no slow Python loops!)
    raised = salaries * 1.10
    print(f"\n10% salary raise : {raised}")
    print(
        f"Mean={salaries.mean():.2f}, Median={np.median(salaries):.2f}, "
        f"Min={salaries.min():.2f}, Max={salaries.max():.2f}, Std={salaries.std():.2f}"
    )

    # Boolean masking: select elements meeting a condition
    high_salaries = salaries[salaries >= 70000]
    print(f"Salaries >= 70000: {high_salaries}")


def demonstrate_pandas(
    employees_path: Path = DATA_DIR / "employees_raw.csv",
    departments_path: Path = DATA_DIR / "departments.csv",
    export_dir: Path = OUTPUT_DIR,
) -> Path:
    """Demonstrate Pandas Series, DataFrames, cleaning, grouping, merging, and export."""
    print("\n=== 2. PANDAS FUNDAMENTALS ===")

    # Series: a single labeled column
    bonus_series = pd.Series([5000, 7000, 4500], name="bonus", index=["A", "B", "C"])
    print(f"Series example:\n{bonus_series}")

    # Reading CSV files into DataFrames
    employees = pd.read_csv(employees_path)
    departments = pd.read_csv(departments_path)
    print(f"\nLoaded employees shape: {employees.shape}")
    print("First 3 rows:\n", employees.head(3).to_string(index=False))

    # Data types
    print("\nColumn data types:\n", employees.dtypes)

    # Missing values & duplicate records
    print("\nMissing values per column:\n", employees.isna().sum())
    print(f"\nExact duplicate rows: {int(employees.duplicated().sum())}")

    # Clean data: drop exact duplicates, then fill missing values safely (no chained inplace)
    cleaned = employees.drop_duplicates().copy()
    cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    cleaned["salary"] = cleaned["salary"].fillna(cleaned["salary"].median())
    cleaned["performance_score"] = cleaned["performance_score"].fillna(
        cleaned["performance_score"].median()
    )
    cleaned["city"] = cleaned["city"].fillna("Unknown")

    # Filtering & sorting
    high_earners = cleaned[cleaned["salary"] >= 78000].sort_values(
        by="salary", ascending=False
    )
    print("\nFiltered & sorted (salary >= 78000, top 5):")
    print(high_earners[["name", "department", "salary"]].head(5).to_string(index=False))

    # Grouping & aggregation
    dept_summary = (
        cleaned.groupby("department", as_index=False)
        .agg(
            employee_count=("emp_id", "count"),
            avg_salary=("salary", "mean"),
            avg_performance=("performance_score", "mean"),
        )
        .sort_values(by="avg_salary", ascending=False)
    )
    print("\nGrouped summary by department:")
    print(dept_summary.to_string(index=False))

    # Joining / merging datasets (left join keeps every employee record)
    enriched = pd.merge(cleaned, departments, on="department", how="left")
    print("\nMerged sample (employees + departments):")
    print(
        enriched[["emp_id", "name", "department", "department_head", "salary"]]
        .head(4)
        .to_string(index=False)
    )

    # Exporting cleaned & enriched dataset
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / "employees_cleaned.csv"
    enriched.to_csv(export_path, index=False)
    print(f"\nExported cleaned dataset to: {export_path}")
    return export_path


def main() -> int:
    """Run both NumPy and Pandas demonstrations."""
    demonstrate_numpy()
    demonstrate_pandas()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
