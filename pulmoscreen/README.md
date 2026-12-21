# PulmoScreen

Complete, leakage-safe machine learning project on a small **survey lung cancer** dataset: exploratory analysis, baselines, eight model families, tuning judged against fold noise, decision-threshold analysis, a single honest test evaluation with bootstrap confidence intervals, interpretability, export, and a Streamlit app.

> **Scientific warning.** Educational project trained on a very small, self-reported survey. The model is **not a medical device** and must never be used to diagnose, rule out or screen for lung cancer. A prediction cannot replace a medical examination.

## Results at a glance

Task: binary classification of `LUNG_CANCER` (YES / NO). After removing 33 exact duplicates, 276 rows remain (238 YES, 38 NO; 86.2 % YES): the **positive class is the majority**, so a model answering YES for everybody already gets about 0.86 accuracy.

Final model: **logistic regression** (L1, C = 18.5, balanced class weights), decision threshold **0.276** (catches at least 95 % of YES in out-of-fold predictions).

### Cross-validation (repeated stratified 5-fold x 3, same folds for all models)

| Model | ROC-AUC | PR-AUC | Balanced acc. | Specificity | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.928 | 0.989 | 0.803 | 0.756 | 0.900 |
| Random Forest | 0.897 | 0.981 | 0.751 | 0.556 | 0.939 |
| Extra Trees | 0.893 | 0.978 | 0.769 | 0.633 | 0.921 |
| SVM (RBF) | 0.886 | 0.980 | 0.780 | 0.689 | 0.906 |
| HistGradientBoosting | 0.856 | 0.970 | 0.779 | 0.689 | 0.905 |
| KNN | 0.851 | 0.965 | 0.557 | 0.144 | 0.921 |
| Gradient Boosting | 0.835 | 0.968 | 0.636 | 0.300 | 0.933 |
| Decision Tree | 0.753 | 0.931 | 0.729 | 0.656 | 0.863 |
| Dummy (stratified) | 0.505 | 0.865 | 0.505 | 0.144 | 0.865 |
| Dummy (most frequent) | 0.500 | 0.864 | 0.500 | 0.000 | 0.927 |
| **Logistic Regression (tuned)** | 0.905 | 0.984 | 0.790 | 0.711 | 0.907 |
| **Random Forest (tuned)** | 0.897 | 0.982 | 0.774 | 0.633 | 0.927 |
| **SVM (RBF) (tuned)** | 0.931 | 0.989 | 0.846 | 0.844 | 0.904 |

### Test set (used once; 56 rows, only 8 NO cases)

| Metric | Majority dummy | Final @ 0.5 | Final @ 0.276 | 95 % bootstrap CI (0.276) |
|---|---|---|---|---|
| ROC-AUC | 0.500 | 0.953 | 0.953 | 0.891 to 0.995 |
| PR-AUC | 0.857 | 0.993 | 0.993 | 0.983 to 0.999 |
| Balanced accuracy | 0.500 | 0.875 | 0.896 | 0.760 to 0.990 |
| Recall (YES) | 1.000 | 0.875 | 0.917 | 0.833 to 0.979 |
| Specificity (NO) | 0.000 | 0.875 | 0.875 | 0.625 to 1.000 |
| Precision (YES) | 0.857 | 0.977 | 0.978 | 0.935 to 1.000 |
| F1 (YES) | 0.923 | 0.923 | 0.946 | 0.896 to 0.989 |
| Accuracy | 0.857 | 0.875 | 0.911 | 0.839 to 0.982 |

How to read it: the test score is above the cross-validation score (ROC-AUC 0.953 vs 0.905 +/- 0.055), within one CV standard deviation, and rests on 8 NO cases. Accuracy and F1 confidence intervals include the majority dummy's values; ROC-AUC, specificity and balanced accuracy are what separate the model from the baseline.

## Architecture

```mermaid
flowchart LR
    A[survey_lung_cancer.csv<br/>309 rows] --> B[Cleaning<br/>remove 33 duplicates]
    B --> C[Stratified split FIRST<br/>220 train / 56 test]
    C --> D[Pipelines fitted on train only<br/>impute, scale AGE, encode]
    D --> E[Baselines + 8 models<br/>repeated stratified CV 5x3]
    E --> F[Tuning of 3 candidates<br/>random then grid search]
    F --> G[Threshold on out-of-fold<br/>predictions]
    G --> H[Final model selection]
    H --> I[(Test set: used ONCE<br/>bootstrap 95% CI)]
    H --> J[Interpretability<br/>coefficients, permutation importance]
    H --> K[Export<br/>joblib + JSON metadata]
    K --> L[Streamlit app<br/>single + batch prediction]
```

## Repository structure

```
pulmoscreen/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                      # Streamlit application
├── data/
│   └── survey_lung_cancer.csv
├── notebooks/
│   ├── lung_cancer_ml_project.ipynb            # full pipeline (sections 01-18), paths relative to notebooks/
│   └── lung_cancer_ml_project_executed.html    # executed export used for the reports
├── models/                     # pulmoscreen_model.joblib + pulmoscreen_metadata.json (see models/README.md)
├── outputs/                    # written by the notebook: figures, CSV / JSON results, models, cache
├── reports/
│   ├── PulmoScreen_EDA_report.html
│   └── PulmoScreen_Global_Analysis_Report.docx
└── docs/figures/               # figures taken from the executed notebook
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Reproduce everything (about a minute): run the notebook top to bottom
jupyter lab notebooks/lung_cancer_ml_project.ipynb     # writes outputs/models/*.joblib and *.json

# 2. Launch the app (looks in models/ then outputs/models/)
streamlit run app.py
```

The app offers a single-prediction form, batch CSV prediction with download, an adjustable decision threshold, out-of-range warnings, an "About the model" tab (metrics read from the exported metadata) and a permanent scientific warning. Accepted CSV columns: `GENDER` (M/F), `AGE`, and the 13 binary columns coded 1 = no / 2 = yes (or no / yes).

## Methodology

- **Anti-leakage:** exact duplicates removed before the split; stratified split first; imputation, scaling and encoding inside scikit-learn pipelines fitted on training data only; model selection by cross-validation on the training set; the test set is used once, behind a guard in the notebook.
- **Validation:** repeated stratified 5-fold CV (15 splits) computed once and reused by every model; out-of-fold predictions computed once and reused for thresholds. Each validation fold holds only 6 NO cases, so scores are noisy.
- **Metrics:** ROC-AUC, PR-AUC, balanced accuracy and specificity first; accuracy, recall, precision and F1 always read against the majority-class dummy.
- **Model comparison:** per-fold paired differences with a corrected resampled t-test (approximate, no multiple-comparison correction).
- **Tuning:** random search then a local grid on logistic regression, random forest and SVM, compared with fold standard deviation.
- **Threshold:** five strategies compared on out-of-fold predictions; operating point targets 95 % recall of YES (a policy choice for a screening-type tool); bootstrap shows the threshold is unstable.
- **Speed:** shared folds, parallelism at the CV level only, pipeline caching, early stopping for boosting, no `SVC(probability=True)`.

## Key findings

- Single features are weak predictors (largest correlation with the target 0.33; smoking 0.06; age 0.09), but the **number of "yes" answers** separates the classes well (mean 4.0 for NO vs 7.7 for YES): the signal is additive.
- Untuned logistic regression (ROC-AUC 0.928) is statistically tied with random forest, extra trees and SVM; gradient boosting, KNN and decision tree are clearly worse. Complexity buys nothing.
- **No tuning gain exceeded the fold noise.** The tuned logistic regression (0.905) was slightly below the untuned one in CV; the tuned SVM (0.931) only matched it.
- F1 and accuracy mislead: the "everybody YES" dummy scores F1 0.927 in CV; KNN and gradient boosting behave like it at the default cut-off (specificity 0.144 and 0.300).
- Most important features: chronic disease, fatigue and coughing; age, gender and shortness of breath contribute almost nothing. Coefficients are large and unstable (weak regularisation, 220 rows) and should not be read as independent effects.
- No value was imputed (no missing data), so importances cannot be an imputation artifact.

## Limitations

- Very small sample: 276 rows after deduplication, 38 NO cases, 8 in the test set. Wide confidence intervals (specificity 0.625 to 1.000).
- Self-reported survey, not clinical data; label provenance undocumented; the 1 / 2 coding is assumed (1 = no, 2 = yes); one contradictory profile exists.
- The share of YES is far above real-world prevalence: precision and predictive values do not transfer.
- Smoking and age are nearly uninformative, which suggests simulated or constructed data.
- Tuned CV scores are optimistic; the final-model rule did not include the untuned logistic regression as a reference (the tuned version was slightly worse in CV, within noise).
- No external validation, no probability calibration; the threshold is an estimate that depends on the assumed cost of errors.
- Not a medical device. Do not use for diagnosis, exclusion or screening.

## Reports

- `reports/PulmoScreen_EDA_report.html`: illustrated exploratory analysis.
- `reports/PulmoScreen_Global_Analysis_Report.docx`: full analysis (update the table of contents in Word with right-click, Update field).
