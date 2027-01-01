# Day 02 — NumPy, Pandas & Data Quality Report Generator

Day 02 builds core data-handling skills using **NumPy** and **Pandas**, culminating in a reusable **Data Quality Report Generator CLI** that exports structured JSON and Markdown audit reports.

## Objectives

- Understand NumPy arrays, dimensions, shapes, indexing, slicing, and vectorized math.
- Understand Pandas `Series`, `DataFrame`, reading CSVs, dtypes, missing values, duplicates, filtering, sorting, grouping/aggregation, joining/merging, and exporting.
- Build and test a CLI tool that automatically audits any CSV file for common data-quality issues.

## Project Structure

```text
Day_02/
├── data/
│   ├── employees_raw.csv       # Messy 20-row sample dataset (missing values + duplicate)
│   └── departments.csv         # Lookup table for demonstrating pd.merge
├── src/
│   ├── __init__.py
│   ├── numpy_pandas_basics.py  # Executable walkthrough of NumPy & Pandas concepts
│   ├── data_quality_report.py  # Data Quality Report Generator CLI
│   └── exercises.py            # 5 completed NumPy & Pandas exercises
├── tests/
│   └── test_data_quality.py    # Automated pytest suite (27 tests)
├── output/                     # Generated reports & cleaned CSV (created on run)
├── notes.md                    # Mentor learning notes & interview questions
├── requirements.txt            # Compatible package ranges
├── .gitignore
└── README.md
```

## Completed Exercises (`src/exercises.py`)

1. **`exercise_1_normalize_array(values)`** — Min-max normalization to `[0, 1]` using NumPy (handles empty input, single values, equal values, and negative values).
2. **`exercise_2_filter_department(df, department)`** — Filters employees by department and sorts by `salary` descending without mutating the input DataFrame (handles unmatched departments, empty DataFrames, and missing required columns).
3. **`exercise_3_missing_percentage(df)`** — Computes missing-value percentages per column using `df.isna().mean() * 100` (handles both 0-column and header-only empty DataFrames).
4. **`exercise_4_top_city_by_avg_salary(df)`** — Drops exact duplicates, ignores missing/non-numeric `city` and `salary` rows, groups by `city`, and returns `(city_name, average_salary)` for the highest mean.
5. **`exercise_5_add_salary_band(df)`** — Adds `salary_band` (`Low`: `< 65000`, `Mid`: `65000 <= salary < 85000`, `High`: `>= 85000`, missing preserved as `None`/`NaN`) using `np.select()` without mutating the input DataFrame.

## Execution Commands

Run from inside `Day_02/` (using your Python environment with `numpy`, `pandas`, and `pytest`):

```powershell
# 1. Run the NumPy & Pandas fundamentals walkthrough
python -m src.numpy_pandas_basics

# 2. Run all 5 exercises on data/employees_raw.csv
python -m src.exercises

# 3. Generate Data Quality Reports (JSON + Markdown)
python -m src.data_quality_report data/employees_raw.csv --key-column emp_id

# 4. Run individual exercise tests
python -m pytest -k "exercise_1" -v
python -m pytest -k "exercise_2" -v
python -m pytest -k "exercise_3" -v
python -m pytest -k "exercise_4" -v
python -m pytest -k "exercise_5" -v

# 5. Run the complete test suite
python -m pytest -v
```

## Verified Test Results

- `python -m pytest -k "exercise_1" -v` → **`5 passed, 22 deselected in 0.94s`**
- `python -m pytest -k "exercise_2" -v` → **`3 passed, 24 deselected in 0.90s`**
- `python -m pytest -k "exercise_3" -v` → **`3 passed, 24 deselected in 0.91s`**
- `python -m pytest -k "exercise_4" -v` → **`3 passed, 24 deselected in 0.93s`**
- `python -m pytest -k "exercise_5" -v` → **`2 passed, 25 deselected in 1.12s`**
- `python -m pytest -v` → **`27 passed in 1.07s`**

## Expected Output (Data Quality Report on `employees_raw.csv`)

- **Rows:** 20 | **Columns:** 8
- **Exact duplicate rows:** 1 (`emp_id = 102`, Priya Patel)
- **Duplicate `emp_id` values:** 1
- **Missing values detected:** `age` (2), `salary` (1), `city` (1), `performance_score` (1)
- Exports `output/data_quality_report.json` and `output/data_quality_report.md`
- `numpy_pandas_basics` exports `output/employees_cleaned.csv` (19 deduplicated, imputed, department-merged rows)

## Known Limitations

- Checks exact duplicates and a single optional key column; fuzzy/near-duplicate detection (e.g., typo in `name`) is not yet implemented.
- Numeric type inference relies on Pandas defaults; malformed numeric strings (like `"$65,000"`) will appear as string/object dtype and require custom parsing.
- Outlier detection (e.g., IQR / z-score) is left for upcoming EDA & statistics days (Days 03–04).
