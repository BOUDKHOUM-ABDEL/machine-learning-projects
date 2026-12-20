# Heart Disease Risk Predictor

Binary classification on `heart_disease.csv` (10,000 rows, 20 features, target **Heart Disease Status**), built as a structured, leak-free machine-learning project: EDA, preprocessing pipelines, eight model families, repeated cross-validation, tuning, threshold analysis, one-shot test evaluation with confidence intervals, interpretability, export and a Streamlit app.

> **Scientific warning.** Educational project. Not a medical device; do not use it to diagnose, screen or make decisions about any real person. The dataset has no documented origin and its structure suggests simulated data.
>
> **Main finding.** No model, default or tuned, can be distinguished from random guessing on this dataset (test ROC-AUC 0.4704, 95% CI 0.4376 to 0.5033). The application is a prototype and does not claim predictive skill.

## Results

Repeated stratified 5-fold x 3-repeat cross-validation on the 8,000 training rows (default hyperparameters; mean over 15 folds). No-skill reference: ROC-AUC 0.5, PR-AUC 0.200, balanced accuracy 0.5, accuracy 0.80 (majority class).

| Model | ROC-AUC | Std | PR-AUC | Balanced acc. | Train ROC-AUC |
|---|---|---|---|---|---|
| HistGradientBoosting | 0.5072 | 0.0234 | 0.2089 | 0.5000 | 0.7763 |
| Logistic Regression | 0.5052 | 0.0190 | 0.2070 | 0.5000 | 0.5430 |
| Gradient Boosting | 0.5012 | 0.0201 | 0.2044 | 0.5000 | 0.6222 |
| Random Forest | 0.5001 | 0.0186 | 0.2062 | 0.5000 | 1.0000 |
| Extra Trees | 0.4969 | 0.0160 | 0.2059 | 0.5000 | 1.0000 |
| KNN | 0.4938 | 0.0184 | 0.2001 | 0.5005 | 0.6355 |
| SVM (RBF) | 0.4938 | 0.0143 | 0.2040 | 0.5000 | 0.9756 |
| Decision Tree | 0.4915 | 0.0163 | 0.1989 | 0.4998 | 0.6023 |
| Dummy (no skill) | 0.5000 | 0.0000 | 0.2000 | 0.5000 | 0.5000 |

All models are statistically tied with the best one (corrected resampled t-test), and none beats chance (smallest one-sided p = 0.297 for ROC-AUC, 1.0 after Bonferroni adjustment).

**Final model:** Logistic Regression (tuned, `C = 0.00063`), chosen as the simplest of the statistically tied candidates. Test set (2,000 rows, 400 positives), evaluated once:

| Metric | Estimate | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.4704 | 0.4376 to 0.5033 |
| PR-AUC | 0.1873 | 0.1676 to 0.2136 (no skill = 0.200) |
| Balanced accuracy (chosen threshold) | 0.4878 | 0.4632 to 0.5102 |
| Recall (chosen threshold 0.1925) | 0.7700 | 0.7286 to 0.8111 |
| Precision (chosen threshold) | 0.1951 | 0.1763 to 0.2137 |

Permutation test of the test ROC-AUC: p = 0.964. At the chosen threshold 78.9% of the test individuals are labelled positive (lift 0.975): the high recall comes from flagging almost everybody.

![Test ROC and PR curves](docs/figures/13_test_roc_pr.png)

## Architecture

```mermaid
flowchart TD
    A[heart_disease.csv<br/>10,000 rows, 20 features] --> B[EDA<br/>quality, distributions, associations]
    A --> C{Stratified split}
    C -->|80% train| D[Preprocessing Pipeline<br/>impute, encode, scale - fitted on train only]
    C -->|20% test, locked| K
    D --> E[Baselines + 8 model families]
    E --> F[Repeated 5x3 CV<br/>same folds for all models]
    F --> G[Tuning of candidates<br/>Randomized + Grid search]
    G --> H[Out-of-fold threshold analysis]
    H --> I[Final selection<br/>simplest of tied models]
    I --> K[Single test evaluation<br/>bootstrap CI + permutation test]
    K --> L[Interpretability]
    K --> M[Export<br/>joblib + JSON metadata]
    M --> N[Streamlit app.py]
```

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                         # Streamlit application
├── Heart_Disease_ML.ipynb         # notebook, sections 01-18
├── heart_disease.csv              # NOT included: add your copy here
├── outputs/                       # created by the notebook
│   ├── model/                     #   heart_disease_model.joblib, model_metadata.json
│   ├── figures/                   #   PNG figures
│   └── *.csv, *.json              #   model_comparison, final_metrics, classification_report, experiment_summary
├── reports/
│   ├── EDA_Report.html            # illustrated EDA web report
│   ├── Heart_Disease_Analysis_Report.docx
│   └── Heart_Disease_ML_executed.html   # executed notebook export
└── docs/figures/                  # figures used in this README
```

## Quick start (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

:: 1. put heart_disease.csv next to the notebook, then run it end to end
jupyter notebook Heart_Disease_ML.ipynb      :: Kernel > Restart & Run All

:: 2. launch the application (needs outputs/model/ created by the notebook, section 15)
streamlit run app.py
```

On Linux/macOS use `source .venv/bin/activate`. If the model was trained with another scikit-learn version, install the version recorded in `outputs/model/model_metadata.json` (the app also warns about a mismatch). Set `HEART_MODEL_DIR` to load the model from another folder.

## Application

- **Single prediction:** form with all 20 features, with warnings for values outside the training range or unseen categories.
- **Batch prediction:** upload a CSV (template provided), get scores and labels per row plus warnings, and download the results.
- **About the model:** hyperparameters, test metrics with confidence intervals, thresholds, limitations, library versions.
- **Adjustable decision threshold** (sidebar) and a **scientific warning that is always visible**. A prominent notice appears when the test-set confidence interval includes the no-skill value, as is the case here.

## Methodology

- **Anti-leakage:** stratified split first; imputation, encoding and scaling are fitted inside scikit-learn Pipelines on training data only; the test set is used once, for the final evaluation.
- **Preprocessing:** median imputation and scaling (numeric), most-frequent imputation (few missing values), ordinal coding for Low/Medium/High, one-hot for binary variables, `Missing` category for Alcohol Consumption (25.9% missing). A variant with missing-value indicators was tested and made no difference within fold noise.
- **Comparison:** same CV folds computed once and reused; Nadeau-Bengio corrected t-tests against the best model and against chance.
- **Tuning:** top two candidates plus logistic regression; randomized then grid search on the same folds; gains are compared with the fold standard deviation (both gains were smaller than one fold standard deviation).
- **Threshold:** four strategies on out-of-fold predictions (F1, Youden, recall target, cost). Default: recall target 0.80 and a 5:1 cost ratio, both assumptions.
- **Uncertainty:** bootstrap 95% confidence intervals and a label-permutation test on the test set.
- **Speed:** parallel CV and search with single-threaded estimators, `Pipeline(memory=...)` caching, early stopping for boosting models, `SVC(probability=False)`.

## Key findings

1. The numeric variables are flat (uniform) between fixed bounds and the features are practically independent of each other and of the target: the strongest Spearman correlation with the target is 0.0196 (BMI) and the strongest Cramer's V is 0.0278 (Stress Level); neither survives multiple-testing correction.
2. Flexible models memorise noise: Random Forest and Extra Trees reach a training ROC-AUC of 1.000 and about 0.50 in cross-validation.
3. Tuning changes nothing meaningful; the selected logistic regression is regularised almost to a constant predictor.
4. The tuned CV score (0.5154) is optimistic compared with the honest test estimate (0.4704); both are consistent with a true ROC-AUC of 0.5.
5. With no signal, any threshold chosen for high recall labels most people positive: the lift is about 1.

![Metrics vs threshold](docs/figures/11_threshold_curves.png)

## Limitations

- Data of undocumented origin, apparently simulated; no transfer to real patients can be assumed.
- A single train/test split; tuned CV scores are optimistic; a limited hyperparameter search and no feature engineering.
- The recall target and the cost ratio are assumptions, not clinical values.
- SHAP is skipped if the library is not installed.

## Reports

- `reports/EDA_Report.html`: illustrated exploratory analysis with the real tables and figures.
- `reports/Heart_Disease_Analysis_Report.docx`: global analysis (architecture, methodology, results, interpretation, limitations).
