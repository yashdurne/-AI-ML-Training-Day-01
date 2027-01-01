# Day 03 Learning Notes — Exploratory Data Analysis (EDA)

## 1. What is EDA and Why Does It Matter?
- **Exploratory Data Analysis (EDA)** is the process of inspecting, summarizing, and visualizing a dataset *before* choosing or training any ML model.
- It helps catch data-quality problems (missing values, duplicates, weird outliers), understand class balance, spot useful features, and avoid costly modeling mistakes.

## 2. Step-by-Step EDA Checklist
1. **Shape & schema:** `df.shape`, `df.columns`, `df.dtypes`, `df.head()`
2. **Duplicates & missing values:** `df.duplicated().sum()`, `df.isna().sum()`, `df.isna().mean() * 100`
3. **Descriptive statistics:** `mean`, `median`, `std`, `min`, `Q1`, `Q3`, `IQR`, `max`
   - *Tip:* When mean > median, the distribution is typically **right-skewed** (pulled upward by higher values).
4. **Class counts:** `df["passed"].value_counts()`, `df["department"].value_counts()` (watch for small or imbalanced groups!).
5. **Visualizations:** Pick the chart that answers your question.
6. **Evidence-based observations:** Always tie every insight to an actual computed number.

## 3. Chart Selection Guide (Matplotlib)
| Question | Best Chart | Example from Day 03 |
| :--- | :--- | :--- |
| How is a single numeric feature distributed? | **Histogram** | `01_final_score_histogram.png` |
| How many samples are in each category? | **Bar chart** | `02_department_and_pass_counts.png` |
| How do two numeric features relate? | **Scatter plot** | `03_study_hours_vs_final_score.png` |
| Which numeric features move together? | **Correlation heatmap** | `04_correlation_heatmap.png` |
| How does an average metric trend across ordered levels? | **Line chart** | `05_avg_score_by_practice_tests.png` |

## 4. Correlation vs. Causation
- **Correlation** (`r` between `-1` and `+1`) measures how strongly two numeric variables move together linearly.
  - `r ≈ +1`: move together in the same direction.
  - `r ≈ -1`: move in opposite directions.
  - `r ≈ 0`: weak or no linear relationship (a curved relationship can still exist!).
- **Causation** means changing variable A *directly causes* variable B to change.
- **Golden rule:** *Correlation does not imply causation.* Example: `attendance_pct` and `final_score` are positively correlated (`r = 0.619`), but a confounding factor like student motivation or time management likely boosts both!

## 5. Interview Questions to Practice
1. What is the difference between mean and median, and when should you prefer the median?
2. What does IQR (Interquartile Range) measure?
3. Why should you check class counts before training a classifier?
4. Give a real-world example where two variables are correlated without one causing the other.
5. Why do we remove exact duplicates before computing summary statistics and plots?
