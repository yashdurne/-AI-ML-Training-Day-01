# Day 04 — Statistics, Data Splits & Data Leakage

Day 04 builds the statistical discipline required for trustworthy Machine Learning: computing spread metrics, understanding conditional probability, creating reproducible **stratified 70/15/15 train/val/test splits**, and catching **duplicate contamination** and **target leakage** *before* training a single model.

## Objectives

- Compute mean, median, variance (`ddof=1` & `ddof=0`), and standard deviation.
- Analyze numeric **frequency distribution**, **skewness**, and **IQR outliers** (Tukey fences).
- Calculate empirical and conditional probabilities (`P(passed=Yes | study_hours >= 4)`).
- Compare stratified vs. non-stratified train/validation/test splits using a fixed random seed.
- Distinguish exact duplicate rows from **identical** vs. **conflicting** duplicate student IDs and verify zero cross-split ID overlap.
- Detect target leakage (`final_score`) and document a valid, leakage-free splitting strategy for Days 05–10 modeling.

## Project Structure

```text
Day_04/
├── src/
│   ├── __init__.py
│   ├── stats_and_splits.py     # Statistics, probability & stratified split utilities
│   └── leakage_audit.py        # Dataset audit & leakage detection CLI
├── tests/
│   └── test_day04.py           # Automated pytest suite
├── output/                     # Generated audit reports (created on run)
│   ├── dataset_audit.json
│   └── dataset_audit.md
├── pytest.ini                  # Enables pytest imports from both repo root & Day_04/
├── notes.md                    # Beginner mentor notes & interview questions
├── requirements.txt
└── README.md
```

*(Reuses `../Day_03/data/student_performance.csv` directly via relative path — no duplicate dataset copy!)*

## Execution Commands

### From inside `Day_04/`

```powershell
# 1. Run statistics, distribution analysis, probability, and split comparison demo
python -m src.stats_and_splits

# 2. Generate dataset audit & leakage report (JSON + Markdown)
python -m src.leakage_audit

# 3. Run automated tests
python -m pytest -v
```

### From the repository root (`AI-ML Training/`)

```powershell
python -m pytest Day_04/tests -v
```
