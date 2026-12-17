# PlaceWise Predictor

Predicting whether a student is **placed** from pre-placement information, with a leakage-free machine-learning pipeline, an honest evaluation, and a Streamlit application.

> **Scientific warning.** This is an educational project trained on a dataset of undocumented origin. The model estimates a statistical association, not a cause, and its individual predictions are uncertain. **It must not be used to select, rank, advise or reject real students.**

## Contents

- [Project at a glance](#project-at-a-glance)
- [Results](#results)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Methodology](#methodology)
- [Key findings](#key-findings)
- [Limitations](#limitations)
- [Reproducibility](#reproducibility)

## Project at a glance

| Item | Value |
|---|---|
| Dataset | `student_career_success_dataset.csv`, 50,000 students, 29 columns, no missing values |
| Target | `Placement_Status` (Placed 78.08%, Not Placed 21.92%) |
| Task | Binary classification, imbalanced classes |
| Features used | 20 (13 numeric, 7 categorical); `Gender` and `Age` excluded on purpose |
| Final model | Logistic Regression (tuned `C`), decision threshold 0.729 |
| Protocol | Stratified 80/20 split first, 5-fold CV on the 40,000 training rows, test set scored once |

## Results

### Model comparison (5-fold stratified cross-validation, mean ± standard deviation)

| Model | ROC-AUC | PR-AUC (Not Placed) | Balanced accuracy at 0.5 | Fit time per fold |
|---|---|---|---|---|
| **Logistic Regression** | **0.8115 ± 0.0049** | **0.5819 ± 0.0139** | 0.652 ± 0.0045 | 1.0 s |
| Gradient Boosting | 0.8083 ± 0.0047 | 0.5755 ± 0.0117 | 0.6536 ± 0.0052 | 21.8 s |
| Extra Trees | 0.8074 ± 0.0050 | 0.5755 ± 0.0111 | 0.6412 ± 0.0032 | 39.7 s |
| HistGradientBoosting | 0.8072 ± 0.0051 | 0.5728 ± 0.0108 | 0.6497 ± 0.0048 | 4.6 s |
| Random Forest | 0.8065 ± 0.0051 | 0.5739 ± 0.0115 | 0.6468 ± 0.0051 | 38.0 s |
| KNN | 0.7987 ± 0.0056 | 0.5550 ± 0.0109 | 0.6336 ± 0.0045 | 0.6 s |
| Decision Tree | 0.7928 ± 0.0065 | 0.5351 ± 0.0118 | 0.6381 ± 0.0130 | 0.8 s |
| SVM (RBF) | 0.7305 ± 0.0077 | 0.5276 ± 0.0111 | 0.6334 ± 0.0044 | 154.1 s |
| Majority-class baseline | 0.5000 | 0.2192 | 0.5000 | n/a |

The four best models are within one fold standard deviation of each other. Tuning gained +0.0001 (Logistic Regression), +0.0008 (Gradient Boosting) and +0.0022 (Extra Trees) ROC-AUC, all far below the fold standard deviation of about 0.005, so the simplest model was kept.

### Final evaluation on the held-out test set (10,000 students, scored once)

| Metric | Majority baseline | Model at threshold 0.729 | 95% bootstrap CI |
|---|---|---|---|
| ROC-AUC | 0.5000 | **0.8029** | 0.7919 to 0.8136 |
| PR-AUC (Placed) | 0.7808 | 0.9192 | 0.9116 to 0.9263 |
| PR-AUC (Not Placed) | 0.2192 | 0.5673 | 0.5442 to 0.5888 |
| Balanced accuracy | 0.5000 | **0.7322** | 0.7208 to 0.7426 |
| Accuracy | 0.7808 | 0.7788 | 0.7709 to 0.7864 |
| Precision (Placed) | 0.7808 | 0.8922 | 0.8847 to 0.8992 |
| Recall (Placed) | 1.0000 | 0.8152 | 0.8066 to 0.8234 |
| F1 (Placed) | 0.8769 | 0.8520 | 0.8460 to 0.8578 |

Not Placed students: precision 0.4965, recall 0.6492 (2,192 students in the test set).
At the default threshold of 0.5 the same model reaches accuracy 0.8188 but balanced accuracy only 0.6551, because it labels almost everyone "Placed".

![Test evaluation](figures/test_roc_pr_calibration.png)

## Architecture

```mermaid
flowchart LR
    A[CSV: 50,000 students] --> B[Audit: drop ID, leakage and redundant columns]
    B --> C[Stratified split 80/20]
    C -->|train 40,000| D[Pipeline: impute, encode, scale]
    C -->|test 10,000 locked| H
    D --> E[5-fold CV of 8 model families]
    E --> F[Tuning of 3 tied families]
    F --> G[Out-of-fold threshold analysis]
    G --> I[Final model: Logistic Regression]
    I --> H[Single test evaluation and bootstrap CI]
    I --> J[Export: joblib and JSON metadata]
    J --> K[Streamlit app]
```

![Architecture](figures/architecture.png)

## Repository structure

```
.
├── app.py                              Streamlit application
├── Student_Career_Success_ML.ipynb     Full notebook (sections 01 to 18)
├── requirements.txt
├── README.md
├── .gitignore
├── models/                             placement_model.joblib, model_metadata.json (notebook section 15)
├── outputs/                            model_comparison.csv, final_metrics.json, classification_report.json,
│                                       experiment_summary.json, cv_fold_scores.csv, ... (notebook section 16)
├── figures/                            Figures produced by the notebook
└── reports/
    ├── EDA_Report_Student_Career_Success.html
    ├── Global_Analysis_Report_Student_Career_Success.docx
    └── Student_Career_Success_ML_executed.html
```

`models/` and `outputs/` are created by the notebook on your machine. Commit `models/placement_model.joblib` and `models/model_metadata.json` if you want the app to run straight after cloning (the model file is a few kilobytes).

## Quick start

```bash
# 1. Environment (Python 3.12 or newer)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Data: put student_career_success_dataset.csv in the project root (it is not redistributed here)

# 3. Re-run the analysis (roughly 30 minutes on a 16-core machine; the SVM and the Extra Trees search dominate)
jupyter lab Student_Career_Success_ML.ipynb      # Run All

# 4. Launch the application
streamlit run app.py
```

If `models/placement_model.joblib` and `models/model_metadata.json` are missing, the app shows a message explaining how to create them. The model must be loaded with the same scikit-learn version that saved it (1.8.x).

## Methodology

1. **Audit before modelling.** Four columns describing the placement itself (`Company_Tier`, `Career_Field`, `Placement_Mode`, `Starting_Salary_USD`) match "Not Placed" exactly and were dropped as leakage. `Employability_Score` is reproduced by the other columns (linear R² = 1.000000) and was dropped as redundant. `Student_ID` was dropped.
2. **Split first.** Stratified 80/20 split before any statistic is learned. The test set is scored once.
3. **No leakage by construction.** Imputation, encoding and scaling live inside scikit-learn pipelines and are re-fitted in every fold.
4. **Fair comparison.** The same five folds are computed once and reused by every model, by the tuning searches and by the out-of-fold predictions. All (model, fold) tasks run in parallel on single-threaded models.
5. **Honest metrics.** ROC-AUC, PR-AUC of both classes and balanced accuracy are reported next to the majority-class baseline, because accuracy and F1 are inflated by the 78% majority class.
6. **Noise awareness.** A model counts as tied with the best when it is within one fold standard deviation; tuning gains are compared with the same standard deviation.
7. **Threshold as a cost decision.** Seven strategies are computed on out-of-fold predictions and compared. The exported threshold (0.729) maximises balanced accuracy.
8. **Uncertainty.** Test metrics come with bootstrap 95% confidence intervals (1,000 resamples).
9. **Responsible use.** `Gender` and `Age` are not model inputs; performance by gender, major and year is audited descriptively.

## Key findings

- **The signal has a ceiling around ROC-AUC 0.81.** Eight model families, from a linear model to boosted trees, end up within 0.005 of each other (the SVM is clearly worse), and tuning changes nothing beyond noise. The limit comes from the information in the variables, not from the algorithm.
- **Accuracy is a misleading metric here.** At the exported threshold the test accuracy (0.7788) is slightly below the "everyone placed" rule (0.7808), while balanced accuracy rises from 0.50 to 0.73 and PR-AUC for Not Placed from 0.22 to 0.57.
- **Flags are weak evidence.** About half of the students labelled "Not Placed" were in fact placed (precision 0.4965).
- **What the model uses:** Interview score, programming skill, internships, projects completed, problem solving, CGPA and communication skills carry the signal (permutation importance and coefficients agree). `Resume_Score` has the strongest univariate effect (Cohen's d 1.14) but adds little once its correlated components are known, and 64% of students sit at its maximum of 100.
- **No contribution from:** teamwork, hackathons, GitHub, LinkedIn, leadership, attendance, university year, major, academic-performance label and English-proficiency label (coefficients and permutation importances are about zero), although some of them show strong univariate differences in the EDA.
- **Validation split versus cross-validation versus test:** ROC-AUC 0.820 on the single validation split, 0.8116 in tuned CV, 0.8029 on the test set (CI 0.792 to 0.814). A single split overstated performance; the test interval contains the CV value.
- **Uneven error profile across majors.** With one global threshold, Business Analytics and Electrical Engineering students are labelled "Not Placed" far more often than they were in fact not placed (predicted placed rate about 38% against about 62% actual), whereas for Artificial Intelligence and Software Engineering the model finds only about 42 to 44% of students who were not placed.
- **No imputation artefact:** the data has no missing values.

## Limitations

- The origin of the data is undocumented, and structure such as an exact linear composite score suggests it may be generated or heavily processed. Results describe this dataset only and have not been validated on any other population or period.
- Predictive variables are associations, not levers a student can pull; ceilings in `Resume_Score`, `Internships` and `Communication_Skills` limit what they can reveal.
- The threshold encodes an assumption that both kinds of error cost the same. Other strategies are listed in `outputs/threshold_strategies.csv` and in the app.
- One random split of one dataset; no external validation. SHAP was not computed (package not installed in the run).
- Excluding `Gender` and `Age` does not guarantee fairness; other variables can act as proxies, and small groups (for example "Other" gender, 204 test students) give unreliable estimates.
- A placement score can be misused to rank or exclude students. The app displays the scientific warning on every page.

## Reproducibility

Random seed 42; Python 3.13.7, NumPy 2.3.3, pandas 2.3.3, scikit-learn 1.8.0 on Windows. The metadata file `models/model_metadata.json` records the versions, parameters, threshold and test metrics of the exported model.
