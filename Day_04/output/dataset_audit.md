# Day 04 - Dataset Audit & Valid Splitting Strategy

## 1. Dataset Overview

- **Source dataset:** `student_performance.csv`
- **Raw rows:** 62
- **Exact duplicate rows:** 2
- **Duplicate `student_id` values:** 2
- **Clean unique rows:** 60
- **Random seed used:** `42`

## 2. Core Statistics (`final_score`, deduplicated)

- **Mean:** 66.11 | **Median:** 64.45
- **Sample Variance (`ddof=1`):** 163.2724 | **Sample Std:** 12.7778
- **Population Variance (`ddof=0`):** 160.5512 | **Population Std:** 12.6709

## 3. Distribution Analysis (`final_score`, deduplicated)

- **Skewness:** 0.254 (approximately symmetric)
- **Quartiles & IQR:** Q1 = 56.075, Q3 = 75.625, IQR = 19.55
- **Tukey Outlier Fences:** lower = `26.75`, upper = `104.95`
- **IQR Outliers Detected:** 0 (`[]`)

| Score Bin | Count | Share % |
| :--- | ---: | ---: |
| `39.10 - 48.60` | 4 | 6.67% |
| `48.60 - 58.10` | 13 | 21.67% |
| `58.10 - 67.60` | 16 | 26.67% |
| `67.60 - 77.10` | 14 | 23.33% |
| `77.10 - 86.60` | 10 | 16.67% |
| `86.60 - 96.10` | 3 | 5.00% |

## 4. Probability Fundamentals

- `unique_students`: **60**
- `P(passed=Yes)`: **0.4667**
- `P(passed=No)`: **0.5333**
- `P(study_hours>=4)`: **0.3621**
- `P(passed=Yes | study_hours>=4)`: **0.8571**
- `P(passed=Yes | study_hours<4)`: **0.2432**

## 5. Duplicate Contamination Check (Naive vs. Valid Split)

- **Exact duplicate rows:** 2
- **Duplicate `student_id` rows:** 2
- **Identical duplicate IDs (safe to drop):** `['S1003', 'S1015']`
- **Conflicting duplicate IDs (manual review required):** `[]`
- **Naive split (before deduplication):** `1` leaked ID(s) across splits (`has_cross_split_leakage=True`)
  - train & val: `['S1003']` | train & test: `[]` | val & test: `[]`
- **Valid split (after deduplication):** `0` leaked ID(s) across splits (`has_cross_split_leakage=False`)

## 6. Target Leakage Findings

- **`final_score`** (`corr = 0.8314`): Perfectly separates target classes (direct target leakage!)

## 7. Documented Valid Splitting Strategy (70% / 15% / 15%)

1. **Deduplicate first** (remove exact duplicates and verify entity IDs do not overlap across splits).
2. **Drop identifier & leaked columns** (`student_id`, and any target-leaking feature flagged above).
3. **Use stratified splitting** on `passed` with a fixed `random_state` so class proportions match across train, validation, and test.
4. **Fit preprocessing ONLY on the training split** (e.g., median imputation, scaling, encoding inside a Scikit-learn `Pipeline` — coming on Day 06!) to prevent preprocessing leakage.
5. **Keep the test set locked** until final model evaluation.

### Resulting Valid Split Breakdown

| Split | Rows | Fraction | Positive (`Yes`) | Positive Rate |
| :--- | ---: | ---: | ---: | ---: |
| `train` | 42 | 70.00% | 20 | 47.62% |
| `validation` | 9 | 15.00% | 4 | 44.44% |
| `test` | 9 | 15.00% | 4 | 44.44% |

### Recommended Safe Modeling Features (for Days 05–10)

- `department, study_hours, attendance_pct, sleep_hours, practice_tests, previous_score`

### Missing Values Requiring Train-Only Imputation

- `study_hours`: 2 missing value(s)
- `attendance_pct`: 1 missing value(s)
- `sleep_hours`: 1 missing value(s)
- `previous_score`: 1 missing value(s)
