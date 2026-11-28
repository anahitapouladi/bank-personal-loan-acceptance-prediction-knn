# Technical Validation Report | Bank Personal Loan Acceptance Prediction | KNN

## Current notebook and dataset (November 2026)

The current notebook has **61 cells (25 code and 36 Markdown)**. Its source file is `notebooks/Bank_Personal_Loan_Acceptance_Prediction_KNN.ipynb`.

The previous independent sequential execution described later in this report used a CSV with **5,001 parsed rows**, including one completely blank row. That is historical audit evidence, not the state of the replacement CSV.

The updated `Bank_Personal_Loan_Acceptance_Prediction_KNN.ipynb` supplied after the Kaggle dataset replacement contains saved outputs for all **25 code cells**, with **no recorded error outputs**. Its outputs report **5,000 CSV rows, zero blank rows, 480 positives, 4,000 training and 1,000 test records**. The selected KNN and test metrics remain unchanged: **k=51**, Manhattan distance, distance weighting; selected threshold **0.15**; **TP=85, FN=11, FP=12, TN=892**, AP approximately **0.9570** and ROC-AUC approximately **0.9908**.

A few secondary training metrics differ in this run: tuned Logistic Regression selects **C=1000**, with training CV AP approximately **0.8414** (previously C=100 and AP 0.8417); removing Income gives an AP drop of approximately **0.2234** (previously 0.2233). These are small run-specific differences.

**Verification scope:** This update checks the supplied notebook's saved execution outputs. It does **not** claim a new independent full-kernel or sequential execution of the replacement dataset, and does not supersede the method or outcome of the earlier audit below.

---

## Previous Execution Audit (Historical Reference)

The following checks describe an **earlier 60-cell notebook run with the older CSV**. They are retained for traceability and should not be read as independent execution evidence for the current 61-cell notebook.

### 1. Scope and verification method

This document records the technical checks reported for `notebooks/Bank_Loan_KNN.ipynb` using the project CSV. The review covers notebook structure, saved outputs, an independent sequential Python execution of the code cells, reported model metrics, and consistency between figures and written interpretations.

The audit documents **what was checked and what the results support**. It does not substitute for external validation or claim that a separate fresh Jupyter-kernel run was completed.

### 2. Notebook and execution checks

| Check | Verified result |
|---|---|
| Notebook format | Valid `nbformat` v4 |
| Notebook structure | 60 cells: 25 code and 35 Markdown |
| Independent sequential Python execution | 25 of 25 code cells completed successfully |
| Execution warnings | None reported in the independent run |
| Figures | 13 plots, with 13 corresponding PNG exports |
| Source data | 5,001 parsed rows, including one completely blank row |
| Usable records | 5,000 customers after removing the blank row |
| Target distribution | 480 positive / 4,520 negative (9.6% positive) |
| Stratified split | 4,000 training / 1,000 test; 384 / 96 positives |

The independent execution used **scikit-learn 1.8.0**. The notebook also contains saved outputs for all 25 code cells. The execution check ran the cells sequentially in Python; it should **not** be described as a completed, independent Jupyter-kernel `Restart & Run All` session.

### 3. Model-selection and held-out results

| Metric or setting | Verified value |
|---|---:|
| CV protocol | 5-fold stratified CV on training data |
| Best KNN | k=51, Manhattan (`p=1`), distance weighting |
| Selected KNN training CV AP | **0.9318** |
| Across-fold AP standard deviation | 0.0110 |
| Tuned Logistic Regression training CV AP | 0.8417 |
| Logistic Regression best C in recorded run | 100 |
| Training OOF threshold | **0.15** |
| Training OOF F1 at threshold 0.15 | 0.8682 |
| Held-out test AP | **0.95699** |
| Held-out test ROC-AUC | 0.99082 |
| Test precision at 0.15 | 0.8763 |
| Test recall at 0.15 | **0.8854** |
| Test F1 at 0.15 | 0.8808 |

The selected KNN's confusion matrices, with rows representing actual classes and columns predicted classes, are:

| Threshold | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Default 0.50 | 904 | 0 | 65 | 31 |
| Training-selected 0.15 | **892** | **12** | **11** | **85** |

At threshold 0.15, test accuracy is **0.9770**. The ranking metrics AP and ROC-AUC are unchanged by the threshold adjustment.

### 4. Figure-to-text consistency checks

- **Threshold trade-off:** Training OOF F1 stays above 0.85 from 0.12 through 0.18; the endpoint F1 values are approximately 0.8550 and 0.8547. At threshold 0.41, precision reaches 1.0 while recall is approximately 0.4089. The narrative correctly attributes high precision at larger thresholds to the small number of flagged customers.
- **Neighborhood sensitivity:** For distance-weighted Manhattan KNN, CV AP at k=31, 41, 51, and 61 is 0.9274, 0.9313, 0.9318, and 0.9297. These values are within approximately 0.005 of the best tested result.
- **Logistic Regression sensitivity:** CV AP for C=1, 10, 100, and 1000 is 0.8410, 0.8416, 0.8417, and 0.8415. The near-flat scores support the statement that the precise best C does not materially affect the comparison with KNN.
- **Drop-column diagnostic:** Removing Age and Experience together produces an **AP drop of −0.0139**, consistent with the additional bar in the final chart. Negative AP drops indicate small CV improvements when a feature is omitted, not established reasons to remove it.
- **Held-out confusion matrices:** The chart and printed outputs match the counts at thresholds 0.50 and 0.15 in the table above.
- **Exported figures:** All 13 PNG images correspond to the notebook's saved figure outputs.

The full-model AP standard deviation across CV folds is about 0.011. Small negative drop-column changes of comparable size should be described cautiously. The diagnostic does not establish causality, feature redundancy, or statistically significant improvements.

### 5. Uncertainty and methodological limitations

The notebook reports **2,000 percentile bootstrap resamples** of the held-out test observations, keeping the fitted model and selected threshold fixed. The approximate conditional 95% AP interval is **0.926–0.982**; the recall interval at threshold 0.15 is **0.819–0.944**.

The following qualifications apply:

1. The highest CV AP comes from hyperparameter selection and is **not an unbiased nested-CV estimate**.
2. Training OOF threshold selection uses KNN hyperparameters chosen on the same training dataset; the OOF F1 is therefore not a fully nested performance estimate.
3. Test bootstrap intervals hold the model and threshold fixed. They do not capture uncertainty from retraining, reselection, or dataset shift.
4. Test AP being higher than training CV AP is a split-specific observation. Overlap with the conditional bootstrap interval is descriptive, **not a formal test comparing the two estimators**.
5. The dataset has no time-based validation or independent external cohort. Earlier development iterations also explored this dataset, so the random held-out split should not be represented as a never-seen external evaluation.
6. The analysis does not establish probability calibration, fairness, business value, or suitability for loan approval or other lending decisions.

### 6. Publication conclusion

In the reported independent sequential check, the final notebook was structurally valid, all 25 code cells completed, and the metrics and 13 figures agreed with the checked outputs. The project is suitable as a **reproducible educational machine-learning portfolio example**, with the limitations above retained in the public documentation.


## Publication-package checks

The publication package preserves the provided notebook and includes 13 PNG images extracted from its saved figure outputs. Image extraction does **not** constitute another training run. The public `.gitignore` excludes the source CSV until redistribution rights are independently confirmed. Repository-local paths in the README assume the documented folder layout. Any later changes to notebook data or execution environment should prompt a fresh metric and figure review.
