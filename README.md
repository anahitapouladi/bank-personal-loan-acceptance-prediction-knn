# Bank Personal Loan Acceptance Prediction | KNN

**How do scaling and the decision threshold change whom a KNN classifier identifies as likely to accept a personal-loan offer?**

In this educational portfolio project, I model **acceptance of a personal-loan marketing offer**—not loan approval, repayment, eligibility, or credit risk. I compare simple baselines, tune KNN using training-only cross-validation, and explore how changing the decision threshold changes missed acceptances and unnecessary outreach. The results are for a historical dataset and are **not deployment evidence**.

## Results at a glance

| Item | Recorded result |
|---|---|
| Usable data | 5,000 customers; no completely blank rows in the replacement CSV; 480 acceptances (9.6%) |
| Split | 4,000 training / 1,000 held-out test, stratified (seed 42) |
| Features | 11 predictors after excluding `ID` and `ZIP Code` |
| Tuned KNN | k = 51; Manhattan distance; distance weights |
| Mean 5-fold training CV average precision | KNN **0.9318**; tuned Logistic Regression **0.8414** |
| Test average precision / ROC-AUC | **0.9570 / 0.9908** |
| Decision threshold | **0.15**, selected to maximize training out-of-fold F1 |
| Test precision / recall / F1 at 0.15 | **0.8763 / 0.8854 / 0.8808** |

The held-out test set contains 96 offer acceptances. The same fitted KNN model gives different classification results at these two thresholds:

| Held-out test outcome | Default threshold 0.50 | Training-selected threshold 0.15 |
|---|---:|---:|
| Positive customers detected (TP) | 31 | **85** |
| Positive customers missed (FN) | 65 | **11** |
| False alerts / extra outreach (FP) | 0 | **12** |
| Precision | 1.000 | 0.876 |
| Recall | 0.323 | **0.885** |
| F1 | 0.488 | **0.881** |

**Interpretation:** Lowering the threshold identified 54 more accepting customers on this test split and flagged 12 additional non-accepting customers. The threshold was selected *without looking at test labels*; it optimizes a statistical F1 proxy, **not measured campaign profit**. Its underlying KNN scores have not been shown to be calibrated probabilities.

## What I worked through

1. **Data checks:** check for fully blank rows (none in the replacement CSV); mark 52 negative `Experience` entries as missing for training-fold imputation; retain legitimate zero `Mortgage` values; preserve `CCAvg` units.
2. **Meaningful distances:** exclude `ID` and `ZIP Code`, one-hot encode `Education`, and impute/scale numeric predictors within a `Pipeline` and `ColumnTransformer`.
3. **Fair model comparison:** compare a dummy baseline, unscaled/scaled KNN and Logistic Regression on common stratified training folds; tune both KNN and Logistic Regression using average precision (AP).
4. **Threshold analysis:** select 0.15 on training out-of-fold predictions, and then evaluate the selected KNN on the held-out test set.
5. **Interpretation and uncertainty:** report ROC/PR curves, confusion matrices, conditional bootstrap intervals and a training-only drop-column sensitivity diagnostic.

### Scaling mattered in this experiment

![Training CV scaling comparison](images/scaling_cv_comparison.png)

For five-neighbor KNN, mean training CV AP increased from **0.4213 without numeric scaling** to **0.8195 with scaling**. This is an observation about this dataset and setup, not a general guarantee.

### Threshold choice changed the mistakes

![Training OOF threshold trade-off](images/threshold_tradeoff.png)

![Held-out test confusion matrices at two thresholds](images/confusion_matrices.png)

![Held-out test precision-recall curve](images/precision_recall_curve.png)

### Feature sensitivity is not causality

![Training CV drop-column sensitivity](images/drop_column_sensitivity.png)

Removing Income or Education reduced mean training CV AP by approximately **0.2234** and **0.1758**, respectively, under the fixed diagnostic. These values do **not** measure causal effects. The reported model retains its original feature set.

The [images folder](images/) includes all **13 charts** extracted from the notebook’s saved figures; they were not independently regenerated during packaging.

## Project links

- [GitHub repository](https://github.com/anahitapouladi/bank-personal-loan-acceptance-prediction-knn)
- [Kaggle profile](https://www.kaggle.com/anahitapouladi) — add the direct notebook link once the published URL has been verified.

## Repository layout

```text
bank-personal-loan-acceptance-prediction-knn/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── Bank_Personal_Loan_Acceptance_Prediction_KNN.ipynb
├── docs/
│   ├── Project_Notes.md
│   └── Validation_Report.md
├── images/
│   └── 13 PNG charts
└── data/
    └── .gitkeep
```

## Reproduce the notebook

1. Obtain `Bank_Personal_Loan_Modelling.csv` from the [Kaggle dataset linked in the notebook](https://www.kaggle.com/datasets/teertha/personal-loan-modeling). Verify that the downloaded data correspond to the described 5,000 usable records; the public repository intentionally does **not** bundle the CSV until redistribution permission is confirmed.
2. Place the file at `data/Bank_Personal_Loan_Modelling.csv` in the repository root. The notebook also searches `../data/`, its current folder and Kaggle input directories.
3. Use **Python 3.9 or later**, install dependencies and open the notebook:

   ```bash
   python -m pip install -r requirements.txt
   jupyter notebook notebooks/Bank_Personal_Loan_Acceptance_Prediction_KNN.ipynb
   ```

4. In Jupyter, use **Kernel → Restart & Run All** and check every cell. On Kaggle, attach the dataset via **Add Input** and use **Run All**. Library version differences may change minor decimals; `requirements.txt` is a compatibility list, **not** an exact lockfile.

**Dataset reference:** [Personal Loan Modeling on Kaggle](https://www.kaggle.com/datasets/teertha/personal-loan-modeling), as cited in the notebook. Confirm that the page and license remain accessible and that its CSV matches this analysis before publishing. Do not infer redistribution permission from public availability.

## Limits and next steps

- There is no campaign timestamp, later cohort or independent external evaluation. A random split cannot establish future generalization; earlier project iterations also explored this dataset.
- The threshold is chosen for out-of-fold F1, not marketing value or a specified customer-contact capacity. The probability-like KNN scores are not shown to be calibrated.
- Selected-model CV performance and training OOF threshold selection are not fully nested, and the reported test bootstrap intervals condition on the fitted model/threshold.
- The dataset does not establish whether all features were available before outreach. Fairness, subgroup performance and customer impact require separate study, particularly for variables such as Age and Family.
- **Do not use this analysis for actual loan approval or credit decisions.**

If I extended the project, I would use a later campaign cohort, test calibration and threshold stability, compare models at a fixed outreach budget, and assess subgroup performance.

For details, see [Project Notes](docs/Project_Notes.md) and [Validation Report](docs/Validation_Report.md). The [notebook](notebooks/Bank_Personal_Loan_Acceptance_Prediction_KNN.ipynb) contains all runnable code and saved figures.
