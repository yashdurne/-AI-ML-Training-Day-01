# Day 03 — Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview

- **Raw rows:** 62
- **Unique rows (after dropping exact duplicates):** 60
- **Exact duplicate rows:** 2
- **Columns:** 9 (`student_id, department, study_hours, attendance_pct, sleep_hours, practice_tests, previous_score, final_score, passed`)
- **Total missing cells:** 5

## 2. Missing Values & Data Types

| Column | Dtype | Missing Count | Missing % |
| :--- | :--- | ---: | ---: |
| `student_id` | `str` | 0 | 0.00% |
| `department` | `str` | 0 | 0.00% |
| `study_hours` | `float64` | 2 | 3.23% |
| `attendance_pct` | `float64` | 1 | 1.61% |
| `sleep_hours` | `float64` | 1 | 1.61% |
| `practice_tests` | `int64` | 0 | 0.00% |
| `previous_score` | `float64` | 1 | 1.61% |
| `final_score` | `float64` | 0 | 0.00% |
| `passed` | `str` | 0 | 0.00% |

## 3. Descriptive Statistics (Deduplicated Data)

| Feature | Count | Min | Q1 | Median | Mean | Q3 | Max | Std | IQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `study_hours` | 58 | 0.5 | 2.28 | 3.2 | 3.38 | 4.67 | 6.3 | 1.45 | 2.4 |
| `attendance_pct` | 59 | 47.9 | 62.45 | 72.5 | 71.58 | 80.05 | 98.0 | 12.22 | 17.6 |
| `sleep_hours` | 59 | 4.5 | 6.05 | 6.7 | 6.81 | 7.45 | 9.0 | 1.07 | 1.4 |
| `practice_tests` | 60 | 0.0 | 2.0 | 3.0 | 2.55 | 3.0 | 7.0 | 1.53 | 1.0 |
| `previous_score` | 59 | 35.0 | 54.45 | 66.1 | 63.87 | 72.9 | 85.7 | 13.36 | 18.45 |
| `final_score` | 60 | 39.1 | 56.08 | 64.45 | 66.11 | 75.62 | 96.1 | 12.78 | 19.55 |

## 4. Visualizations

- `output/figures/01_final_score_histogram.png`
- `output/figures/02_department_and_pass_counts.png`
- `output/figures/03_study_hours_vs_final_score.png`
- `output/figures/04_correlation_heatmap.png`
- `output/figures/05_avg_score_by_practice_tests.png`

## 5. Five Evidence-Based Observations

1. **Data quality issues require cleaning before modeling:** Raw file has 62 rows with **2 exact duplicate row(s)** (60 unique students) and **5 missing cell(s)** across columns (highest: `study_hours` with 2 missing).
2. **Score distribution is slightly right-skewed around the pass cutoff:** `final_score` spans `39.1` to `96.1` with mean `66.11` above median `64.45` (IQR: `19.55`). Pass outcome counts are nearly balanced (`No`: 32, `Yes`: 28).
3. **Study hours show the strongest linear association with final score:** `study_hours` has Pearson `r = 0.833` with `final_score`, followed by `practice_tests` (`r = 0.679`) and `attendance_pct` (`r = 0.619`).
4. **Weak correlations should not be over-interpreted:** `sleep_hours` (`r = -0.141`) and `previous_score` (`r = 0.083`) show weak linear relationships with `final_score` in this sample — correlation does **not** prove causation, and confounding variables (such as motivation) matter.
5. **Department representation is uneven:** `ECE` has 20 unique students while `ME` has only 6. Evaluating model metrics per department later will be important so small groups are not masked by overall accuracy.

> **Reminder — Correlation vs. Causation:** High Pearson correlation means two variables move together in this dataset; it does **not** prove one directly causes the other. Always check for confounders (e.g., overall study discipline affects both attendance and practice tests).
