# Day 03 — Exploratory Data Analysis (EDA)

Day 03 applies structured **Exploratory Data Analysis (EDA)** to a beginner-friendly student performance dataset (`62` raw rows, `60` unique students) using **Pandas**, **NumPy**, and **Matplotlib**.

## Objectives

- Inspect dataset dimensions, data types, missing values, and duplicate rows.
- Compute descriptive statistics (mean, median, std, quartiles, IQR) and class counts.
- Explain correlation vs. causation accurately using real computed correlations.
- Generate **five** clear Matplotlib visualizations and **five** evidence-based observations.
- Verify the full pipeline with automated `pytest` tests.

## Project Structure

```text
Day_03/
├── data/
│   └── student_performance.csv     # Synthetic reproducible dataset (seed=42)
├── src/
│   ├── __init__.py
│   └── eda_analysis.py             # Modular EDA & chart-generation pipeline
├── tests/
│   └── test_eda.py                 # Automated pytest suite
├── output/                         # Generated JSON/Markdown reports & 5 PNG charts
│   ├── eda_report.md
│   ├── eda_summary.json
│   └── figures/
│       ├── 01_final_score_histogram.png
│       ├── 02_department_and_pass_counts.png
│       ├── 03_study_hours_vs_final_score.png
│       ├── 04_correlation_heatmap.png
│       └── 05_avg_score_by_practice_tests.png
├── notes.md                        # Beginner EDA notes & interview questions
├── requirements.txt
└── README.md
```

*(Note: `student_performance.csv` is a reproducible synthetic teaching dataset generated with `numpy.random.default_rng(42)`, including 5 injected missing values and 2 exact duplicate rows for practicing EDA checks.)*

## Execution Commands

Run from inside `Day_03/`:

```powershell
# 1. Run full EDA pipeline (saves reports + 5 Matplotlib PNGs)
python -m src.eda_analysis

# 2. Run automated tests
python -m pytest -v
```
