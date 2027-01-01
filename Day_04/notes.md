# Day 04 Learning Notes — Statistics, Data Splits & Data Leakage

## 1. Descriptive Statistics Refresher
- **Mean:** Arithmetic average (`sum / n`). Sensitive to extreme outliers.
- **Median:** Middle value when sorted. Robust to outliers.
- **Variance:** Average squared distance from the mean.
  - Sample variance (`ddof=1`) divides by `n - 1` (standard for real datasets/samples).
  - Population variance (`ddof=0`) divides by `n`.
- **Standard Deviation (`std`):** Square root of variance — brings spread back into the **original units** (e.g., exam score points).

## 2. Distribution Analysis: Frequency, Skewness & IQR Outliers
- **Frequency distribution:** Groups continuous values (like `final_score`) into equal-width bins so you can see where most students cluster without reading every single number.
- **Skewness:** Measures asymmetry around the mean:
  - `|skew| < 0.5`: approximately symmetric
  - `0.5 <= |skew| < 1.0`: moderately skewed
  - `|skew| >= 1.0`: strongly skewed (`+` right tail pulls mean > median; `-` left tail pulls mean < median)
- **IQR Outlier Rule (Tukey fences):**
  - `IQR = Q3 - Q1` (spread of the middle 50% of values)
  - Lower fence = `Q1 - 1.5 * IQR`, Upper fence = `Q3 + 1.5 * IQR`
  - Any point outside `[lower_fence, upper_fence]` is flagged for inspection (outliers aren't always errors — inspect before removing!).

## 3. Probability Fundamentals for ML
- **Empirical probability:** `P(A) = count(A) / total_count` (e.g., fraction of students who passed).
- **Conditional probability:** `P(A | B)` = probability of `A` given `B` already happened (e.g., `P(passed=Yes | study_hours >= 4)`). Classification models literally try to learn `P(target | features)`!

## 4. Why Three Splits? (Train / Validation / Test)
- **Train (70%):** Used to fit model parameters and preprocessing transformers.
- **Validation (15%):** Used to compare models, tune hyperparameters, and pick thresholds.
- **Test (15%):** Locked away and used **once** at the very end to measure honest generalization to unseen data.
- **Stratified splitting (`stratify=y`):** Preserves class proportions across every split (critical when classes are imbalanced or datasets are small!).
- **Random seed (`random_state=42`):** Makes splits 100% reproducible so experiments can be compared fairly.

## 5. Three Classic Types of Data Leakage
1. **Target leakage:** Including a feature that directly reveals or is computed after the target (e.g., `final_score` perfectly separates `passed = final_score >= 65`!). Your model would score ~100% in testing and fail in real life because `final_score` isn't known before the exam!
2. **Duplicate contamination:** Splitting *before* removing duplicates puts copies of the same record in both train and test, artificially inflating test scores.
   - Always distinguish **exact duplicate rows** (identical across every column — usually safe to drop with `drop_duplicates()`) from **conflicting duplicate IDs** (same `student_id`, different values — requires manual investigation before dropping!).
3. **Preprocessing leakage:** Computing mean/median imputation, scaling, or encoding on the *entire* dataset before splitting leaks test distribution statistics into training. Fix: fit transformers **only on train** (using a Scikit-learn `Pipeline` — Day 06!).

## 6. Interview Questions to Practice
1. What is the difference between sample variance (`ddof=1`) and population variance (`ddof=0`)?
2. Why do we keep a separate **validation** set instead of tuning hyperparameters on the **test** set?
3. When is **stratified** splitting essential compared to plain random splitting?
4. Give an example of **target leakage** and **preprocessing leakage** in a real ML project.
5. Why should you set a fixed `random_state` in ML experiments?
