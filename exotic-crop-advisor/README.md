# 🌱 Exotic Crop Advisor

Multiclass crop recommendation for 14 exotic crops from soil, climate, site and budget variables, built as a complete, leakage-safe machine learning project: EDA, baselines, cross-validation, tuning, confidence threshold, single test evaluation with bootstrap confidence intervals, interpretability, and a Streamlit application.

> **Scientific warning.** Educational decision-support prototype, not agronomic, financial or investment advice. The dataset looks synthetic (clipped values, crop-specific generators) and the model has never been validated on real farms, soils or climates. It only knows 14 crops. Do not choose a crop for real land from its output alone.

## Results

Dataset: 14 000 rows, 14 balanced crops (1 000 each), 11 numeric features and `Soil_Type`. Chance level: 7.14% accuracy. Split: 11 200 train / 2 800 test (stratified, done first).

### Cross-validation (5 stratified folds, training set, default hyperparameters)

| Model | Accuracy | Macro-F1 | ROC-AUC (OvR) |
|---|---|---|---|
| Random Forest | 0.9868 ± 0.0027 | 0.9868 ± 0.0027 | 0.9998 |
| Extra Trees | 0.9860 ± 0.0024 | 0.9860 ± 0.0024 | 0.9997 |
| HistGradientBoosting | 0.9849 ± 0.0023 | 0.9849 ± 0.0022 | 0.9998 |
| Gradient Boosting | 0.9844 ± 0.0022 | 0.9844 ± 0.0021 | 0.9998 |
| SVM (RBF) | 0.9810 ± 0.0024 | 0.9810 ± 0.0024 | 0.9992 |
| Logistic Regression | 0.9781 ± 0.0026 | 0.9781 ± 0.0026 | 0.9995 |
| KNN | 0.9754 ± 0.0043 | 0.9755 ± 0.0043 | 0.9992 |
| Decision Tree | 0.9726 ± 0.0031 | 0.9726 ± 0.0030 | 0.9852 |
| Dummy (majority/prior) | 0.0714 ± 0.0000 | 0.0095 ± 0.0000 | 0.5000 |

Random Forest, Extra Trees and HistGradientBoosting are statistically tied (gaps below the fold standard deviation of about 0.0027).

### Tuning (random search then grid refinement, macro-F1 on the same folds)

| Model | Default | Tuned | Gain | Gain / fold std |
|---|---|---|---|---|
| Random Forest | 0.9868 | 0.9874 | +0.0006 | 0.23 |
| Extra Trees | 0.9860 | 0.9868 | +0.0008 | 0.34 |
| HistGradientBoosting | 0.9849 | 0.9861 | +0.0012 | 0.52 |

All gains are below one fold standard deviation: they should not be read as real improvements, and tuned CV scores are optimistic.

### Final model: HistGradientBoosting, evaluated once on the test set (2 800 rows)

| Metric | Estimate | 95% bootstrap CI |
|---|---|---|
| Accuracy | 0.9832 | 0.9782 to 0.9879 |
| Balanced accuracy | 0.9832 | 0.9785 to 0.9877 |
| Macro-F1 | 0.9832 | 0.9785 to 0.9877 |
| Macro one-vs-rest ROC-AUC | 0.99978 | 0.99967 to 0.99988 |
| Macro PR-AUC | 0.99723 | 0.99583 to 0.99839 |
| Top-2 accuracy | 1.0000 | n/a |
| Log-loss | 0.0401 | n/a |
| MCC | 0.9819 | n/a |

Tuned CV macro-F1 was 0.9861, the test macro-F1 0.9832: a gap of 0.0029, about one fold standard deviation. With the confidence threshold of 0.881 (chosen on training out-of-fold data), the model answered 96.79% of test rows with 99.56% accuracy and flagged 35 of the 47 errors as uncertain.

## Architecture

```mermaid
flowchart LR
    A[exotic_crops_balanced.csv<br/>14 000 rows] --> B[EDA]
    B --> C[Stratified split FIRST<br/>train 11 200 / test 2 800]
    C --> D[Pipeline<br/>impute, scale / one-hot, model<br/>fitted on training rows only]
    D --> E[Baselines + 8 model families]
    E --> F[5-fold CV, shared folds<br/>out-of-fold scores computed once]
    F --> G[Tuning: random + grid<br/>top 3 candidates]
    G --> H[Confidence threshold<br/>precision target 0.995]
    G --> I[Final model selection<br/>rule fixed before the test]
    I --> J[Single test evaluation<br/>bootstrap 95% CI]
    I --> K[Interpretability + shortcut ablation]
    J --> L[model/ + results/]
    L --> M[Streamlit app.py]
```

![Architecture](figures/architecture.png)

## Repository structure

```
exotic-crop-advisor/
├── app.py                          # Streamlit application
├── advisor.py                      # prediction helpers (no Streamlit dependency)
├── exotic_crops_notebook.ipynb     # the full project, 18 sections
├── requirements.txt
├── .gitignore
├── data/
│   └── exotic_crops_balanced.csv
├── model/                          # written by the notebook: exotic_crop_model.joblib, model_metadata.json
├── results/                        # written by the notebook: model_comparison.csv, final_metrics.json,
│                                   #   classification_report.json, experiment_summary.json
├── figures/                        # plots from the executed notebook
├── reports/
│   ├── eda_report.html             # illustrated EDA web report
│   ├── global_report.docx          # global analysis report (Word)
│   └── notebook_executed.html      # executed notebook export (source of every number above)
└── tests/
    └── test_advisor.py             # plumbing tests with a throwaway model
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. **Get the model files.** Run `exotic_crops_notebook.ipynb` from top to bottom (about 5 to 15 minutes). Sections 15 and 16 write `model/` and `results/`. If you already ran it, copy those two folders from the notebook's working directory next to `app.py`.
2. **Start the app:**
   ```bash
   streamlit run app.py
   ```
3. **Optional checks:** `python tests/test_advisor.py`.

The app has three tabs: single prediction (with example profiles per crop, an adjustable minimum-confidence slider in the sidebar, out-of-range warnings and a permanent scientific warning), batch prediction from a CSV with a downloadable result, and an "About the model" tab.

## Methodology

- **Anti-leakage:** stratified split first; imputation, scaling and one-hot encoding inside sklearn Pipelines, fitted on training rows only; the test set is used once, in section 13.
- **Fair comparison:** the same stratified 5-fold splits for every model, computed once; out-of-fold predictions computed once and reused.
- **Noise awareness:** differences smaller than the fold standard deviation are not interpreted. Tuned CV scores are treated as optimistic; the test score with bootstrap intervals (1 000 resamples) is the honest estimate.
- **Metrics:** accuracy, balanced accuracy, macro-F1, macro one-vs-rest ROC-AUC, PR-AUC, top-2 accuracy, log-loss. With 14 balanced classes the first three nearly coincide.
- **Decision threshold (multiclass version):** a minimum confidence on the top probability, chosen for a precision target on out-of-fold training predictions; below it the app answers "uncertain".
- **Speed:** parallel cross-validation with single-threaded estimators, early stopping for boosting models, histogram boosting, no SVM probability estimation.
- **Final model rule (fixed before the test):** candidates within one fold standard deviation of the best are tied; among them keep models with probabilities and take the lowest out-of-fold log-loss.

## Key findings

- The problem is easy: Logistic Regression already reaches 0.9781 macro-F1 in cross-validation; the tuned final model adds about 0.8 points.
- 40 of the 47 test errors are confusions among **Mangosteen, Rambutan and Vanilla** (recall 0.92, 0.93, 0.95). Eleven crops reach a recall of 99% or better.
- ROC-AUC (0.9998) and PR-AUC (0.9972) are saturated: they cannot separate the candidate models.
- **Shortcut variables.** Permutation importance ranks `Soil_Type` (0.559) and `Budget_per_Acre` (0.243) first. Removing them (final hyperparameters, 5-fold CV):

| Variant | CV macro-F1 | Drop vs all features |
|---|---|---|
| All features | 0.9861 ± 0.0027 | 0.0000 |
| Without Budget_per_Acre | 0.9763 ± 0.0029 | 0.0098 |
| Without Soil_Type | 0.9795 ± 0.0034 | 0.0066 |
| Without both | 0.9664 ± 0.0066 | 0.0197 |

- Low permutation importance does not mean low information: Phosphorous has η² 0.85 but an importance of 0.0002, because N, P and K are correlated (0.82 to 0.86).
- A plot made of training medians gets a top confidence of 7.2% (about chance), and the app answers "uncertain": an average of 14 crops matches none of them.

![Test confusion matrix](figures/13_4_test_confusion.png)
![Threshold trade-off](figures/11_4_threshold_tradeoff.png)

## Limitations

- Data look simulated (humidity capped at exactly 95, pH at 4.5, organic carbon at 0.3); scores describe how well generated crop profiles are recovered, not field performance.
- Only 14 crops; no price, yield, season, irrigation or disease information.
- `Soil_Type` and `Budget_per_Acre` are near-labels in this dataset; budget is a constraint, not a growing condition.
- The calibration plot (section 11.5) was made for the Random Forest, not for the final HistGradientBoosting; its threshold was checked empirically on the test set (12 errors remained among 2 710 answered rows).
- SHAP is optional and was not run (package not installed).

## Reproducibility

Python 3.13.7, numpy 2.3.3, pandas 2.3.3, scikit-learn 1.8.0, seed 42. The numbers in this README come from `reports/notebook_executed.html`.
