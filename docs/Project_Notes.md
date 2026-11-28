# Project Notes | Bank Personal Loan Acceptance Prediction | KNN

These notes expand on the decisions behind my notebook and give me a reference for technical discussions and interviews. The notebook contains the runnable analysis; here I focus on the reasoning, trade-offs, and limitations.

## 1. What am I trying to predict?

The target is `Personal Loan`, where `1` means a customer accepted a personal-loan offer and `0` means they did not. This is a **marketing-response classification** problem. It is not a model of repayment, creditworthiness, loan eligibility, or the causal effect of receiving an offer.

The dataset contains **5,000 customer records** with no completely blank rows: 480 acceptances and 4,520 non-acceptances. The positive class represents **9.6%** of customers. The data do not include campaign dates or the financial costs of outreach.

## 2. Cleaning and feature representation

I make a few deliberate choices before modeling:

- **`ID`:** I exclude the customer identifier because its numerical value has no meaningful distance interpretation.
- **`ZIP Code`:** I exclude it because ZIP codes identify geographic areas; subtracting two ZIP numbers does not measure physical distance. I do not attempt to reconstruct geography from the codes.
- **`Experience`:** I mark the 52 negative values as missing rather than taking their absolute values, which would invent an unsupported measurement. A median imputer is fitted inside each training fold.
- **`Mortgage`:** I retain all 3,462 zeros. Having no mortgage is a plausible observation, not automatically a missing value.
- **`CCAvg`:** I preserve the dataset's original units rather than multiplying by 12 without a documented reason.
- **`Education`:** I use one-hot encoding instead of treating category codes as a continuous scale. Binary indicators remain 0/1; numeric features are median-imputed and standardized inside the preprocessing pipeline.

The final representation starts from **11 input features**. Preprocessing is learned from training data within each cross-validation fold, rather than being fitted once on the full dataset.

## 3. Why scaling matters for KNN

KNN makes predictions from distances between observations. Without scaling, variables such as Income and Mortgage can dominate the distance calculation simply because they have larger numerical ranges than binary indicators.

With five neighbors and the same training CV folds, mean average precision (AP) is:

| Model | Training CV AP |
|---|---:|
| KNN without numerical scaling | 0.4213 |
| KNN with numerical scaling | 0.8195 |

This is a substantial improvement for this dataset and representation, not a universal guarantee about scaling.

After tuning, the strongest KNN configuration in the tested grid uses **51 neighbors**, **Manhattan distance (`p=1`)**, and **distance weighting**. Manhattan distance adds absolute differences across dimensions; distance weighting gives closer neighbors greater influence. The combination of standardized numeric variables, one-hot Education indicators, and binary flags defines what “nearby” means in this model.

The distance-weighted Manhattan curve is also reasonably stable: for **k = 31, 41, 51, and 61**, CV AP is **0.9274, 0.9313, 0.9318, and 0.9297**, respectively. All four are within approximately **0.005** of the best tested score.

## 4. Train/test separation and model comparison

I use a stratified 80/20 split with `random_state=42`: **4,000 training customers** (384 positives) and **1,000 test customers** (96 positives). All baseline comparisons, hyperparameter searches, exploratory target-based analysis, and threshold selection use training data.

The model-selection setup is:

- **Cross-validation:** five stratified folds on the training set.
- **KNN search:** k values of 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 61, 81, 101, 151, and 201; uniform or distance weights; Manhattan or Euclidean distance.
- **Logistic Regression search:** `C = [0.001, 0.01, 0.1, 1, 10, 100, 1000]`, evaluated on the same folds with AP as the selection metric.

| Model | Training CV AP |
|---|---:|
| Dummy baseline | 0.0960 |
| Scaled KNN, k=5 | 0.8195 |
| Tuned Logistic Regression | 0.8414 |
| Tuned KNN | **0.9318** |

In the recorded run, Logistic Regression selects **C=1000**. Its AP is nearly flat from C=1 to C=1000 (about **0.8410–0.8414**), so the exact winning C does not change the comparison.

The selected KNN has a five-fold AP standard deviation of about **0.0110**. Its best grid-search score is still a **selection-influenced CV estimate**, not an unbiased nested-CV result. The two algorithms also have different search spaces. I reserve the test set for the chosen KNN rather than using it to pick a winner.

Although this notebook does not use test labels for tuning or threshold selection, earlier iterations of the project explored the same dataset. The random test split is therefore **not an independent external validation cohort**.

## 5. Why average precision rather than accuracy?

Only 9.6% of customers accepted the offer. A classifier that always predicts “no acceptance” would achieve approximately **90.4% accuracy** while finding **none** of the positive customers.

Average precision summarizes precision as recall increases, using the stepwise weighting implemented by scikit-learn. It is not identical to trapezoidal area under the precision–recall curve. AP and ROC-AUC measure **ranking performance** and do not change when I move a classification threshold.

On the held-out test set, the selected KNN reaches **AP = 0.9570** and **ROC-AUC = 0.9908**. These describe performance on this particular split, not future campaign performance.

## 6. Why select a threshold of 0.15?

The conventional 0.50 threshold is not necessarily suitable when the costs of missed positives and unnecessary outreach differ. I use training out-of-fold (OOF) KNN scores and select the threshold that maximizes F1 on a grid from **0.05 to 0.95**, in increments of **0.01**. If scores tie, I choose the higher threshold. This procedure selects **0.15**, with training OOF F1 of approximately **0.8682**.

The training curve does not show a fragile isolated peak: F1 remains **above 0.85 from threshold 0.12 through 0.18**. Precision reaches 1.0 around threshold 0.41 only because far fewer customers are flagged, with a substantial loss of recall. Perfect precision on a small selected group is not the same as a perfect classifier.

The held-out test outcomes make the trade-off concrete:

| Test result | Threshold 0.50 | Threshold 0.15 |
|---|---:|---:|
| True negatives | 904 | 892 |
| False positives | 0 | 12 |
| False negatives | 65 | 11 |
| True positives | 31 | 85 |
| Precision | 1.0000 | 0.8763 |
| Recall | 0.3229 | 0.8854 |
| F1 | 0.4882 | 0.8808 |

At 0.15, I identify **54 additional positive customers**, while also flagging **12 additional negative customers**. The threshold is optimized for F1 as a practical proxy; the dataset does not provide the business costs needed to optimize actual outreach value.

The OOF threshold-selection score is not a fully nested validation estimate because the KNN hyperparameters were selected using the same training data. Also, KNN `predict_proba` scores are neighbor-derived and **should not be interpreted as calibrated acceptance probabilities** without a calibration study.

## 7. What does the bootstrap tell me?

The notebook uses **2,000 bootstrap resamples** of the held-out test observations, keeping the trained model and threshold fixed. Its approximate 95% percentile intervals are:

| Metric | Test estimate | Conditional 95% interval |
|---|---:|---:|
| Average precision | 0.957 | 0.926–0.982 |
| ROC-AUC | 0.991 | 0.982–0.998 |
| Recall at 0.15 | 0.885 | 0.819–0.944 |
| Precision at 0.15 | 0.876 | 0.810–0.937 |
| F1 at 0.15 | 0.881 | 0.830–0.924 |

Test AP is higher than the training CV AP (0.957 versus 0.932). The two values are compatible with the reported conditional interval in a descriptive sense, but **interval overlap is not a formal statistical test comparing CV and test performance**. It does not show that the model improved after tuning.

These intervals do not capture uncertainty from refitting the model, reselecting hyperparameters or thresholds, changing customer populations, or running future campaigns.

## 8. How can I interpret a distance-based model?

KNN does not have linear coefficients or built-in feature importance. Instead, I use a **training-only, fixed-configuration drop-column diagnostic**: remove a feature, rerun five-fold CV, and compare mean AP with the full-feature model.

Here, **AP drop = full-model CV AP − reduced-model CV AP**. A positive number means the reduced model performed worse; a negative number means it performed slightly better on these folds.

| Feature removed | Change in CV AP (AP drop) |
|---|---:|
| Income | +0.2234 |
| Education | +0.1758 |
| Family | +0.0695 |
| CCAvg | +0.0287 |
| CD Account | +0.0050 |
| Experience | −0.0074 |
| Age | −0.0099 |
| Mortgage | −0.0115 |
| **Age + Experience together** | **−0.0139** |

Income and Education show the largest reductions when removed. The small negative drops for Experience, Age, Mortgage, and the combined Age + Experience check indicate **no clear benefit from retaining those dimensions under this particular setup**, not proof that they should be deleted.

Those small improvements are roughly the same order as the full model's across-fold AP standard deviation (**0.011**). This is a descriptive comparison, **not a significance test**. Age and Experience are also highly correlated in the training data (approximately **0.99**), so they may contribute redundant distance information; the diagnostic does not establish that redundancy as the cause of the observed changes. Mortgage is a separate observation and should not be explained by the Age–Experience correlation.

I keep the original feature set for the reported final model. I do not use test performance to choose features, and I treat the drop-column results as hypotheses for a future, separately validated feature-selection experiment—not as causal effects.

## 9. Questions I would prepare for in an interview

**Why keep zero Mortgage values?** A zero can mean the customer has no mortgage. Removing 3,462 such observations would discard valid records and change the population being modeled.

**Why not use the absolute value of negative Experience?** Taking `abs()` assumes I know the intended measurement. I do not, so I mark the 52 invalid values missing and impute using training data within CV.

**Why exclude ZIP Code?** Numerical ZIP differences are not meaningful geographic distances, and a distance-based model would treat them as though they were.

**Why choose AP as the tuning metric?** The positive class is uncommon. AP focuses on positive-class ranking across recall levels, whereas accuracy can remain high even when recall is zero.

**Why tune Logistic Regression?** Comparing a tuned KNN with a completely untuned alternative would be less informative. I use the same folds and an AP-based search, while acknowledging unequal search spaces and model-selection bias.

**Why not choose the threshold using test labels?** Doing so would optimize the reported test result. I select the threshold from training OOF scores and then report test performance at that fixed threshold.

**Does threshold 0.15 mean a 15% chance of acceptance?** No. The KNN score is based on neighbors and is not demonstrated to be calibrated.

**Why not remove Age, Experience, or Mortgage immediately?** The small CV improvements are not decisive and were measured on the same development data. I would need a separate, well-defined validation experiment before changing the published feature set.

**Would I deploy this model at a bank?** Not on this evidence alone. I would first seek a later campaign cohort, assess calibration and subgroup performance, and work with stakeholders on the costs of outreach and missed interest.

## 10. Scope and limitations

This is an educational portfolio project designed for reproducible execution about **personal-loan offer acceptance**, not loan approval, pricing, credit risk, or automated lending decisions. The data has no campaign timeline, external validation cohort, or business cost matrix. It also does not support claims of causal effects or fairness. Age and Family warrant particular care in any real financial or marketing application.

My main conclusion is methodological: **representation, distance choice, and threshold selection all materially affect a KNN classifier**. The reported metrics are useful evidence about this dataset and split, not a claim of production readiness.


## 11. Reproducing the project

The public repository links to the original dataset rather than distributing the CSV by default. Download `Bank_Personal_Loan_Modelling.csv` from the dataset source used for the analysis, put it under `data/`, and run the notebook top to bottom. The dependency ranges are not an exact environment lock, so re-execution should be checked in the target environment.
