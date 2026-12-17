# 🌾 AgriYield Predictor

A complete, leakage-free machine learning study of crop yield (kg per hectare) on the *Smart Farming Crop Yield 2024* dataset, with an exploratory report, a Word report and a Streamlit application.

> **Scientific warning.** In this dataset no recorded variable shows a demonstrable relationship with crop yield, and no tested model beat the simple average yield. The application is an **educational demonstration**, not an agronomic forecast. Do not use it for decisions on planting, investment, insurance, credit or farm management.

**The headline result is a rigorous negative result:** every real model is at best tied with "predict the mean", and the repository documents how that conclusion was reached and checked.

---

## Results

Cross-validation on the 400 training rows (5-fold x 3 repeats = 15 shared folds). The mean baseline is the reference; positive differences are *worse* than the baseline.

| Model | CV RMSE (± fold std) | CV MAE | CV R² | RMSE vs mean baseline |
|---|---|---|---|---|
| **Dummy (mean)** | **1174.3 (± 12.6)** | 1028.8 | −0.000 | reference |
| Dummy (median) | 1175.0 (± 12.8) | 1028.5 | −0.001 | +0.7 |
| HistGradientBoosting (tuned) | 1176.3 (± 13.6) | 1030.5 | −0.004 | +2.0 |
| Gradient Boosting (tuned) | 1176.5 (± 13.4) | 1030.6 | −0.004 | +2.2 |
| KNN (tuned) | 1178.8 (± 13.4) | 1033.2 | −0.008 | +4.5 |
| Gradient Boosting | 1191.1 (± 29.3) | 1039.2 | −0.029 | +16.8 |
| KNN | 1195.7 (± 33.7) | 1038.8 | −0.037 | +21.4 |
| HistGradientBoosting | 1208.2 (± 44.2) | 1056.2 | −0.060 | +33.8 |
| Random Forest | 1215.5 (± 40.2) | 1054.6 | −0.072 | +41.2 |
| Extra Trees | 1230.9 (± 35.7) | 1064.3 | −0.100 | +56.6 |
| Linear Regression | 1246.6 (± 42.9) | 1073.0 | −0.129 | +72.3 |
| SVR (RBF) | 1247.2 (± 53.0) | 1062.5 | −0.130 | +72.8 |
| Decision Tree | 1315.8 (± 44.7) | 1101.9 | −0.256 | +141.5 |

Final test-set evaluation (100 rows, used once; bootstrap 95% confidence intervals, 2,000 resamples):

| Role | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Final | Dummy (mean) | 1168.9 (1072.5 – 1266.9) | 1023.1 (915.1 – 1134.5) | −0.000 (−0.052 – −0.000) |
| Comparison | HistGradientBoosting (tuned) | 1167.7 (1071.2 – 1267.0) | 1022.7 (916.4 – 1134.3) | 0.002 (−0.051 – 0.007) |

Paired bootstrap of the RMSE difference (comparison − final): −1.2 kg/ha (95% CI −5.9 to 3.5): a tie. The 90% empirical prediction interval covers 89% of test yields (95% CI 82–95%) but is about 3,600 kg/ha wide.

---

## Architecture

```mermaid
flowchart LR
    A[Raw CSV<br/>500 farms x 22 cols] --> B[01-04 Loading + EDA]
    B --> C[05 Features + split first]
    C --> D[Train set 400]
    C --> E[Test set 100<br/>used once]
    D --> F[Pipeline: impute + scale + one-hot<br/>fitted on training folds only]
    F --> G[06-07 Baselines + 8 models<br/>15 shared CV folds]
    G --> H[10 Tuning top 3<br/>+ shuffled-target checks]
    H --> I[12 One-standard-error rule<br/>final = mean baseline<br/>comparison = best real model]
    I --> J[13 Test evaluation<br/>bootstrap CI]
    E --> J
    I --> K[15-16 Export<br/>models + metadata + results]
    K --> L[Streamlit app.py]
```

## Repository structure

```
agriyield-predictor/
├── app.py                      # Streamlit application
├── requirements.txt
├── .gitignore
├── README.md
├── data/                       # put Smart_Farming_Crop_Yield_2024.csv here (not included)
├── notebooks/
│   └── Smart_Farming_Crop_Yield_ML.ipynb   # sections 01-18, run top to bottom
├── models/                     # created by the notebook (section 15)
│   ├── final_model.joblib
│   ├── comparison_model.joblib
│   └── model_metadata.json
├── outputs/                    # created by the notebook (sections 05, 07, 16)
│   ├── cleaned_dataset.csv, split_indices.json
│   ├── model_comparison.csv, cv_fold_scores.csv
│   └── final_metrics.json, regression_report.json, experiment_summary.json
├── figures/                    # all figures produced by the notebook
└── reports/
    ├── EDA_report.html         # illustrated exploratory report
    └── Global_Analysis_Report.docx
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Put `Smart_Farming_Crop_Yield_2024.csv` in `data/` and set `DATA_PATH = "../data/Smart_Farming_Crop_Yield_2024.csv"` in section 2.2 of the notebook (the default is a path relative to the notebook's own folder).
2. Run `notebooks/Smart_Farming_Crop_Yield_ML.ipynb` from top to bottom. It writes `models/`, `outputs/` and `figures/` into the notebook's working directory (a few minutes, mostly the shuffled-target experiments).
3. Copy the generated `models/` and `outputs/` folders so that they sit **next to `app.py`** (replacing the empty ones), then start the application:

```bash
streamlit run app.py
```

The application has three tabs: **Single prediction** (form with out-of-range warnings), **Batch prediction** (CSV upload, downloadable results) and **About the model** (cross-validation and test metrics). The sidebar offers an adjustable **prediction-interval level** and a **yield alert threshold**, which are the regression counterparts of a classification decision threshold. The scientific warning is always visible.

> The `.joblib` files depend on the scikit-learn version that created them (see `model_metadata.json`). If you load them with another version, re-run the notebook.

## Methodology

- **Task:** regression on `yield_kg_per_hectare`; metrics MAE, RMSE, R², always reported against the mean baseline.
- **Data handling:** the text `None` in `irrigation_type` and `crop_disease_status` is a real category; the CSV is read with `keep_default_na=False` so that it is not turned into missing values (pandas' default would create 280 fake NaN).
- **Features:** 12 numeric (including the derived `sowing_doy`) and 5 categorical; identifiers and raw dates are dropped.
- **Anti-leakage:** the 80/20 split (stratified on target quantile bins) is the first operation; imputation, scaling and encoding are learned inside Pipelines on the training folds only; the test set is used once, in section 13.
- **Validation:** 15 folds computed once and reused by every model; out-of-fold predictions computed once and reused; fold-by-fold paired comparison with a corrected resampled t-test (the folds overlap).
- **Models:** Dummy (mean, median), Linear Regression, Decision Tree, Random Forest, Extra Trees, KNN, SVR, Gradient Boosting and HistGradientBoosting (early stopping); the top three tuned with `RandomizedSearchCV` then `GridSearchCV`.
- **Noise checks:** every model is cross-validated on shuffled targets (20 repetitions) and the tuning searches are repeated on shuffled targets (3 repetitions).
- **Selection:** one-standard-error rule (simplest model within one fold standard deviation of the best).
- **Uncertainty:** 2,000-resample bootstrap confidence intervals on the test set; 90% empirical prediction interval from out-of-fold residuals.

## Key findings

1. **Clean but uninformative data.** No real missing values, duplicates or outliers; all numeric features and the target have flat (uniform-looking) distributions; the strongest correlation with yield is rainfall at r = −0.077 (p = 0.086, below the ≈ 0.088 needed for p < 0.05); no categorical variable differs significantly in yield (smallest Kruskal–Wallis p = 0.18); coordinates are unrelated to region labels.
2. **No model beats the mean.** 0 of 11 real models (8 untuned, 3 tuned) have a lower CV RMSE than the baseline. The top four untuned models are statistically tied with it; Decision Tree, SVR, Linear Regression and Extra Trees are significantly worse.
3. **Flexible models memorise noise.** Random Forest, Extra Trees and SVR reach a training R² of 0.57–0.64 with a negative cross-validated R².
4. **Tuning gains are inside the noise.** Gains of 14.6–31.8 RMSE units are 0.50–0.72 fold standard deviations, and the tuned models are still 2.0–4.5 units *worse* than the baseline. Tuning on shuffled targets reaches the same scores (about 1,177).
5. **Shuffling the target changes nothing.** Permutation p-values of the real-versus-shuffled comparison range from 0.38 to 1.00 across the real models.
6. **Honest estimate.** The test RMSE of the final model (1,168.9) agrees with its CV RMSE (1,174.3 ± 12.6); there is no sign of leakage and no sign of skill.
7. **Permutation importance on validation folds is within a few kg/ha of zero** for every feature (largest: `pesticide_usage_ml`, +0.85 kg/ha ± 3.46).

## Limitations

- Small sample (400 training and 100 test rows); test confidence intervals are about ± 100 kg/ha wide.
- The dataset has the hallmarks of simulated data (flat distributions, coordinates unrelated to regions); conclusions concern this table only and cannot be generalised to real farms.
- Tuned CV scores are selected on the folds that score them (optimistic); the test score is the honest estimate.
- One observation per farm: no temporal or spatial generalisation can be assessed.
- The fold standard deviation is a rough noise yardstick because the 15 folds overlap.
- SHAP is skipped unless the `shap` package is installed (and not supported for the tuned HistGradientBoosting model anyway).

## Notes

- **Windows cache warnings.** With `Pipeline(memory="cache")` and parallel workers, joblib may print harmless `CacheWarning: Unable to cache to disk` messages. They only mean a transformer was not cached; results are unaffected. Set `CACHE_DIR` handling to `memory=None` in `build_pipeline` to silence them.
- **First timing.** The first model evaluated (≈ 6 s) includes the start-up of the parallel workers, not the model's own cost.

## Reports

- `reports/EDA_report.html`: illustrated exploratory data analysis with the notebook's real tables and figures.
- `reports/Global_Analysis_Report.docx`: complete analysis with architecture, results, test evaluation, interpretability and recommendations.
