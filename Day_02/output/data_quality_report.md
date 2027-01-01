# Data Quality Report

- **Source file:** `data/employees_raw.csv`
- **Rows:** 20
- **Columns:** 8
- **Exact duplicate rows:** 1
- **Completely empty rows:** 0
- **Duplicate `emp_id` values:** 1

## Column Summary

| Column | Dtype | Missing | Missing % | Unique |
| :--- | :--- | ---: | ---: | ---: |
| `emp_id` | `int64` | 0 | 0.00% | 19 |
| `name` | `str` | 0 | 0.00% | 18 |
| `age` | `float64` | 2 | 10.00% | 12 |
| `department` | `str` | 0 | 0.00% | 4 |
| `city` | `str` | 1 | 5.00% | 11 |
| `salary` | `float64` | 1 | 5.00% | 18 |
| `years_exp` | `float64` | 0 | 0.00% | 14 |
| `performance_score` | `float64` | 1 | 5.00% | 14 |

## Numeric Statistics

| Column | Min | Median | Mean | Max | Std |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `emp_id` | 101.0 | 109.5 | 109.6 | 119.0 | 5.76 |
| `age` | 23.0 | 29.0 | 29.06 | 35.0 | 3.15 |
| `salary` | 52000.0 | 75000.0 | 73815.79 | 98000.0 | 13200.6 |
| `years_exp` | 1.0 | 4.25 | 4.67 | 9.5 | 2.32 |
| `performance_score` | 3.6 | 4.4 | 4.31 | 4.9 | 0.38 |

## Warnings
- Found 1 exact duplicate row(s).
- Found 1 duplicate value(s) in key column 'emp_id'.
- Column 'age' has 2 missing value(s) (10.0%).
- Column 'city' has 1 missing value(s) (5.0%).
- Column 'salary' has 1 missing value(s) (5.0%).
- Column 'performance_score' has 1 missing value(s) (5.0%).
