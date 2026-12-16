# Used car price prediction (UK listings)

A complete, leak-free regression project: from exploratory analysis of about 99,000 UK used-car listings to a tuned model, a single honest test evaluation and a Streamlit application.

**Final model:** HistGradientBoosting (tuned, log target), test **MAE £1,076**, **R² 0.969**, median error **5.13%**.

> **Scientific warning.** The model estimates the *asking price* of a used car from a snapshot of UK listings. It is an educational and statistical tool, **not a valuation, an appraisal or financial advice**. It can be wrong for cars unlike the training data (rare models, unusual mileage or year, other countries, other periods) and it cannot see condition, options, service history or accidents. The price range shown by the app is an empirical interval of past errors, not a guarantee.

## Results

Every number below comes from the executed notebook (`notebooks/car_price_prediction_executed.html`).

### Test set (used once, 19,543 cars, 95% bootstrap intervals)

| Metric | Final model | 95% interval | Dummy (median) | Linear Regression (log target) |
|---|---|---|---|---|
| MAE (GBP) | 1,076 | 1,058 to 1,097 | 6,810 | 1,655 |
| RMSE (GBP) | 1,729 | 1,657 to 1,816 | 10,089 | 2,939 |
| R² | 0.969 | 0.966 to 0.972 | -0.054 | 0.911 |
| Median % error | 5.13 | 5.05 to 5.22 | 35.26 | 7.82 |

The final model improves the MAE by £5,734 (interval 5,643 to 5,833) over the median-price baseline and by £579 (interval 554 to 607) over a log-target Linear Regression. The test MAE is £25.6 *below* the cross-validation estimate (1.14 fold standard deviations), so there is no sign of optimism after tuning.

### Cross-validation of the default models (5 folds, same folds for every model)

| Model | MAE in GBP (mean ± fold std) | RMSE | R² | Median % error |
|---|---|---|---|---|
| Extra Trees | 1,111.7 ± 19.0 | 1,958 | 0.961 | 5.15 |
| Random Forest | 1,128.7 ± 16.3 | 1,981 | 0.960 | 5.23 |
| HistGradientBoosting | 1,166.3 ± 15.8 | 1,966 | 0.960 | 5.51 |
| SVR | 1,275.1 ± 23.7 | 2,273 | 0.947 | 5.78 |
| KNN | 1,407.5 ± 27.9 | 2,614 | 0.930 | 6.14 |
| Gradient Boosting | 1,409.1 ± 23.7 | 2,304 | 0.945 | 6.72 |
| Decision Tree | 1,409.8 ± 15.6 | 2,410 | 0.940 | 6.47 |
| Linear Regression (log target) | 1,664.5 ± 26.0 | 3,009 | 0.907 | 7.79 |
| Ridge | 1,664.7 ± 26.4 | 3,007 | 0.907 | 7.80 |
| Dummy (median) | 6,837.2 ± 32.7 | 10,144 | -0.055 | 35.32 |

KNN and SVR were trained on 20,000-row subsamples inside each fold.

### Tuned models (random search, then grid refinement)

| Model | MAE in GBP (mean ± fold std) | RMSE | R² | Median % error | Fit time (s) |
|---|---|---|---|---|---|
| HistGradientBoosting (tuned) | 1,101.7 ± 22.4 | 1,899 | 0.963 | 5.15 | 31 |
| Extra Trees (tuned) | 1,107.9 ± 17.9 | 1,946 | 0.961 | 5.14 | 68 |
| Random Forest (tuned) | 1,121.4 ± 17.3 | 1,950 | 0.961 | 5.21 | 61 |

The three tuned models are **statistically tied** (all within one fold standard deviation of the best). Tuning gained 3.7 GBP (Extra Trees) and 7.3 GBP (Random Forest), far below the fold standard deviation, so those gains are not interpreted. HistGradientBoosting gained 64.5 GBP (5.5%, about four fold standard deviations, on all five folds). The fixed rule picks the fastest of the tied models; it is also the smallest (6.7 MB exported, against roughly 400 to 820 MB estimated for the Random Forest and Extra Trees of the screening stage).

## Architecture

```mermaid
flowchart LR
    A[9 brand CSV files] --> B[Merge and clean text]
    B --> C[EDA report]
    B --> D[Remove exact duplicates]
    D --> E[Stratified split: 80% train, 20% test locked]
    E --> F
    subgraph F[scikit-learn Pipeline, learned on training data only]
        F1[InvalidValueCleaner] --> F2[Median imputation and missing indicators]
        F2 --> F3[TargetEncoder, or one-hot and scaling]
        F3 --> F4[Estimator on log price]
    end
    F --> G[5-fold CV, same folds, 10 models]
    G --> H[Random and grid search, 3 candidates]
    H --> I[Final model: tie rule and size]
    I --> J[Single test evaluation and bootstrap CI]
    I --> K[Export: joblib and metadata]
    K --> L[Streamlit app]
```

![Architecture](figures/architecture.png)

## Repository structure

```
.
├── app.py                      Streamlit application
├── app_utils.py                App logic (validation, prediction, ranges), unit-tested
├── car_utils.py                InvalidValueCleaner, needed to load the saved pipeline
├── requirements.txt
├── model/
│   ├── final_model.joblib      (copy from the notebook outputs, see model/README.md)
│   ├── model_metadata.json     (copy from the notebook outputs)
│   └── reference_quantiles.json
├── notebooks/
│   ├── car_price_prediction_.ipynb              Notebook without outputs (sections 01 to 18)
│   └── car_price_prediction_executed.html       Executed export with all results
├── reports/
│   ├── EDA_report.html                          Illustrated EDA report
│   └── Global_Analysis_Report.docx              Global analysis report
├── figures/                    Figures produced by the notebook, plus the architecture diagram
├── results/                    Result tables extracted from the executed notebook
├── tests/test_app_utils.py     Unit tests of the app logic (synthetic data)
└── data/README.md              Where to get the raw files
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the application** (needs `model/final_model.joblib` and `model/model_metadata.json`, see `model/README.md`):

```bash
streamlit run app.py
```

The app has a single-car form, a batch CSV prediction with download, an "About the model" tab, an adjustable prediction range (50%, 80% or 90%), an adjustable tolerance threshold to check a listed price, warnings for inputs outside the training range, and a permanent scientific warning.

**Reproduce the notebook:** download the nine brand files (see `data/README.md`), set `DATA_DIR` in cell 2.2, and run `notebooks/car_price_prediction_.ipynb` from top to bottom. The notebook writes `outputs/` (model, metadata, result files) and `figures/`. The tuning step is the slowest; lower `N_ITER_RANDOM` in cell 2.2 to shorten it.

**Run the tests:**

```bash
python -m pytest tests
```

## Methodology

- **Data:** nine brand files merged (99,187 rows). 1,475 exact duplicates removed **before** the split (97,712 rows). Impossible years, engine sizes and mpg values are set to missing inside the pipeline.
- **Split:** 80% training (78,169) and 20% locked test (19,543), stratified on price deciles. Part of the training set served as a validation holdout for the first screening only.
- **Leakage control:** all imputation, encoding and scaling live inside scikit-learn pipelines. The five CV folds are computed once and reused by every model. The test set is evaluated once, with bootstrap confidence intervals.
- **Preprocessing:** median imputation with missing-value indicators; target encoding for tree models, one-hot encoding with scaling for linear models, KNN and SVR; target `log(1 + price)` converted back to GBP, so every metric is in pounds.
- **Models:** Dummy, Linear Regression, Ridge, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, KNN and SVR.
- **Metrics:** MAE, RMSE, R², median absolute percentage error, residual and error analysis by price band.
- **Tuning:** randomized search (15 candidates) then a small grid around the best, on the same folds; gains are compared with the fold standard deviation.
- **Final choice:** lowest CV MAE, with models within one fold standard deviation treated as tied and the fastest of them preferred.

## Key findings

- Price depends mainly on the car model (η² = 0.618), the transmission (0.307), the brand (0.286), the engine size (r = 0.638), the year (Spearman 0.599) and the mileage (r = -0.418). The price is right-skewed (skewness 2.35; -0.08 after a log transform).
- A typical prediction is off by about 5% (median error 5.13% on the test set). Out-of-fold, 78.5% of predictions are within 10% of the asking price and 96.7% within 20%.
- Errors in pounds grow with the price. The most expensive tenth of the cars is under-predicted by about £1,100 to £1,200 on average, and the cheapest tenth is slightly over-predicted.
- The log target helps linear models a lot and the final model slightly (19 GBP, within noise); removing the missing-value indicators changes nothing (3.8 GBP, within noise), so imputation is not driving the results.
- Permutation importance: the car model is by far the most important feature, then year, engine size, mileage and mpg.
- Test listings that share their description with a training listing (2.6%) are not predicted better than the others, so repeated descriptions do not inflate the score.
- Several of the largest errors look like data-entry errors (for example a 2015 BMW 2 Series listed at £123,456, or a price equal to the mileage); they were not removed.

## Limitations

- Asking prices from one UK snapshot, not transaction prices; the model does not transfer to other markets or later price levels.
- No information on condition, options, colour, location or service history.
- Heavy-tailed errors (RMSE is 1.73 times the MAE); rare and expensive cars are the least accurate in pounds.
- Confidence intervals cover sampling variability only, not a change of market or period.
- SHAP explanations and a time-based validation were not run.

## Data and licence

The raw data are not included; see `data/README.md`. Check the licence of the Kaggle dataset before redistributing it. No licence file is provided for this code: add one before publishing.
