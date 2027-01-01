# Day 02 Learning Notes — NumPy & Pandas Foundations

## 1. NumPy Basics
- **Why it matters in AI/ML:** ML models process numbers inside vectors (1D arrays), matrices (2D arrays), and tensors (N-D arrays). NumPy stores homogeneous data in contiguous C memory, making math operations drastically faster than plain Python lists.
- **Key properties:**
  - `arr.ndim` — number of axes (1 for vector, 2 for matrix).
  - `arr.shape` — tuple of sizes along each axis, e.g., `(rows, columns)`.
  - `arr.dtype` — element type (`float64`, `int64`, etc.).
- **Indexing & slicing:** `matrix[row, col]`, `matrix[:, 1]` (all rows, column 1), `matrix[:2, :2]` (top-left 2×2 block).
- **Vectorized math & boolean masking:** `salaries * 1.10` operates on every element at once; `salaries[salaries >= 70000]` filters without a loop.

## 2. Pandas Basics
- **Why it matters in AI/ML:** Real-world datasets arrive as messy CSV/Excel/SQL tables with mixed types, missing values, and duplicates. Pandas is the standard tool for loading, inspecting, cleaning, transforming, and joining tabular data before ML training.
- **Core structures:**
  - `pd.Series` — 1D labeled array (a single column).
  - `pd.DataFrame` — 2D labeled table (rows × columns).
- **Everyday checklist:**
  - Load: `pd.read_csv(path)`
  - Inspect: `df.shape`, `df.head()`, `df.dtypes`, `df.isna().sum()`, `df.duplicated().sum()`
  - Clean: `df.drop_duplicates().copy()`, `df[col].fillna(...)` (avoid chained `inplace=True`!)
  - Filter & sort: `df[df["salary"] >= 78000].sort_values("salary", ascending=False)`
  - Group & aggregate: `df.groupby("department", as_index=False).agg(...)`
  - Join tables: `pd.merge(left, right, on="department", how="left")`
  - Export: `df.to_csv(output_path, index=False)`

## 3. Data Quality Concepts Covered Today
- **Exact duplicate rows** inflate metrics and can leak between train/test splits later!
- **Duplicate key IDs** indicate potential conflicting records for the same entity.
- **Missing values** (`NaN`) break many ML algorithms unless properly handled/imputed.
- **Constant columns** carry zero predictive signal.
- Always **generate a quality report before training any model** ("garbage in, garbage out").

## 4. Exercises Completed & Key Concepts Applied
1. **Min-Max Normalization (`exercise_1_normalize_array`)**: Scales values to `[0, 1]` using `(arr - min) / (max - min)` while guarding against empty arrays (`arr.size == 0`) and zero division (`max == min`).
2. **Safe Filtering & Sorting (`exercise_2_filter_department`)**: Uses `.loc[...]`, `.copy()`, and `sort_values(..., na_position="last")` so the caller's DataFrame is never mutated.
3. **Missing-Value Rates (`exercise_3_missing_percentage`)**: Uses `df.isna().mean() * 100` (because `True == 1`, `False == 0`) and fills `NaN` with `0.0` for header-only empty DataFrames.
4. **Deduplicated Group Aggregation (`exercise_4_top_city_by_avg_salary`)**: Calls `drop_duplicates()` and `dropna(subset=["city", "salary"])` before `groupby("city")["salary"].mean()` and `idxmax()`, preventing duplicate rows from skewing averages.
5. **Conditional Binning (`exercise_5_add_salary_band`)**: Uses `np.select()` with explicit boundary rules (`< 65000`, `65000 <= salary < 85000`, `>= 85000`) and preserves missing salaries as `None`/`NaN` instead of misclassifying them.

## 5. Interview Questions to Practice
1. What is the difference between a Python list and a NumPy `ndarray`?
2. What does `shape = (100, 5)` tell you about a dataset?
3. Explain the difference between a Pandas `Series` and a `DataFrame`.
4. What is the difference between an `inner` join and a `left` join in `pd.merge`?
5. Why should you call `.copy()` after filtering or dropping duplicates before modifying columns?
6. Why is checking duplicate rows **before** train/test splitting critical in Machine Learning?
