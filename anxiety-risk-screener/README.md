# Anxiety Risk Screener

A complete, leakage-safe machine-learning project on a small dataset of digital-behaviour and well-being indicators (500 records). It predicts whether a record reports **high anxiety** (`anxiety_level >= 8`) and ships with a Jupyter notebook, an EDA web report, a Word report and a Streamlit demo.

> **Scientific warning.** This is a statistical exploration on a small dataset of undocumented origin that may be synthetic. It captures associations measured at one moment, not causes, and **cannot diagnose anxiety or any health condition**. Do not use it for clinical, educational, employment, insurance or any other decision about a person.

## Results

Final model: **Logistic Regression** (default settings), decision threshold **0.62**. Test set: 125 records (88 High, 37 Not high), used once. Intervals are bootstrap 95% confidence intervals (2,000 resamples).

| Metric (test set) | Estimate | 95% CI | Always-High baseline |
|---|---|---|---|
| ROC-AUC | 0.727 | 0.623 to 0.819 | 0.500 |
| PR-AUC | 0.860 | 0.778 to 0.928 | 0.704 |
| Balanced accuracy | 0.674 | 0.584 to 0.764 | 0.500 |
| Accuracy | 0.728 | 0.648 to 0.808 | 0.704 |
| Recall (High) | 0.807 | 0.720 to 0.889 | 1.000 |
| Specificity | 0.541 | 0.385 to 0.700 | 0.000 |
| Precision (High) | 0.807 | 0.717 to 0.886 | 0.704 |
| F1 | 0.807 | 0.737 to 0.867 | 0.826 |

Cross-validated ROC-AUC on the training set (5-fold × 3 repeats): **0.750 ± 0.056**. The test ROC-AUC is 0.023 lower, well inside the fold noise.

| Model (CV, 15 folds) | ROC-AUC | PR-AUC | Train–CV gap |
|---|---|---|---|
| Logistic Regression | 0.750 ± 0.056 | 0.869 | 0.02 |
| Extra Trees | 0.741 ± 0.045 | 0.869 | 0.17 |
| Gradient Boosting | 0.733 ± 0.048 | 0.857 | 0.18 |
| Random Forest | 0.719 ± 0.041 | 0.843 | 0.24 |
| HistGradientBoosting | 0.708 ± 0.056 | 0.845 | 0.18 |
| KNN | 0.691 ± 0.054 | 0.831 | 0.08 |
| SVM (RBF) | 0.667 ± 0.036 | 0.813 | 0.19 |
| Decision Tree | 0.664 ± 0.064 | 0.809 | 0.17 |
| Dummy (majority) | 0.500 | 0.704 | 0.00 |

## Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>500 x 9] --> B[EDA and<br/>leakage audit]
    B --> C[Binary target +<br/>stratified split]
    C --> D[Pipelines<br/>imputer, scaler, model]
    D --> E[Repeated CV 5x3<br/>10 models]
    E --> F[Tuning<br/>random + grid]
    F --> G[Threshold on<br/>out-of-fold scores]
    G --> H[Final test<br/>used once]
    H --> I[Export<br/>joblib + JSON]
    I --> J[Streamlit app]
```

## Repository structure

```
anxiety-risk-screener/
├── app.py                                   Streamlit demo
├── mental_health_anxiety_ml_project.ipynb   Full notebook (sections 01-18)
├── requirements.txt
├── data/                                    Input CSV
├── models/                                  final_model.joblib, model_metadata.json (written by the notebook)
├── results/                                 model_comparison.csv, final_metrics.json, classification_report.json, experiment_summary.json
├── reports/
│   ├── eda_report.html                      Illustrated EDA report
│   ├── global_analysis_report.docx          Full analysis report
│   └── notebook_executed.html               Executed notebook export
└── docs/figures/                            Figures used in the reports
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook mental_health_anxiety_ml_project.ipynb   # run from this folder: Restart & Run All
# the notebook writes models/ and results/

streamlit run app.py
```

Load the model with the same scikit-learn version that saved it (see `models/model_metadata.json`).

## Methodology

- **Target.** `high_anxiety = anxiety_level >= 8` (70.4% High). Robustness check on the training set: ROC-AUC 0.750, 0.748 and 0.742 for cut-offs 8, 9 and 10.
- **Leakage control.** `digital_wellbeing_score` is excluded: it is almost exactly `30.4 + 3.0·sleep + 4.0·focus − 3.0·anxiety` (R² = 0.9996). Stratified split first; imputer and scaler live inside scikit-learn pipelines; the test set is used once.
- **Evaluation.** The same 15 repeated stratified folds for all models; ROC-AUC as primary metric; PR-AUC judged against the prevalence (0.704); balanced accuracy; majority-class and stratified dummies as baselines.
- **Tuning.** Randomized search then grid refinement for the top three models. A gain counts only if it exceeds the fold standard deviation and passes a corrected paired test.
- **Threshold.** Chosen on out-of-fold training predictions: maximum balanced accuracy subject to recall of High ≥ 0.80.
- **Final choice.** Among models statistically tied on CV ROC-AUC: the most interpretable, then the least overfit.

## Key findings

- Only `notification_count` and `social_media_time_min` carry signal. Permutation importance (AUC drop on held-out folds): 0.164 ± 0.075 and 0.110 ± 0.046; the other five features are indistinguishable from zero.
- The top five models are statistically tied with Logistic Regression (corrected p ≥ 0.13). More complex models overfit (train–CV gap 0.17 to 0.24) without gaining.
- Tuning gains (+0.000, +0.022, +0.030 AUC) are smaller than the fold standard deviation and are not interpreted as real.
- At the default 0.5 threshold most models flag almost everyone; F1 (0.807) does not beat "always High" (0.826). Accuracy 0.728 is not shown to beat 0.704.
- The model is modestly informative: ROC-AUC 0.727, balanced accuracy 0.674, specificity only 0.54 (17 of 37 Not-high test records flagged).

## Limitations

Small sample (37 Not-high test records, wide intervals); possibly synthetic data; cross-sectional associations only; arbitrary cut-off on a capped scale; the threshold sits at the edge of the recall constraint; no calibration study; no external validation.
