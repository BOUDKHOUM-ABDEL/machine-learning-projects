"""AgriYield Predictor - Streamlit application.

Educational demonstration built on the notebook ``Smart_Farming_Crop_Yield_ML.ipynb``.
It loads the exported pipelines (``models/``) and the metadata file, and offers:

* single prediction with out-of-range / unknown-category warnings,
* batch prediction from a CSV file with downloadable results,
* an adjustable prediction-interval level and a yield alert threshold
  (the regression equivalent of a decision threshold),
* an "About the model" tab with the cross-validation and test metrics.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "outputs"
OUTPUT_DIR = BASE_DIR / "outputs"
MAX_BATCH_ROWS = 20_000
ROLE_LABEL = {"final": "Final model", "comparison": "Comparison model"}


# --------------------------------------------------------------------------- loading
def read_csv_keep_none(source) -> pd.DataFrame:
    """Read a CSV keeping the text 'None' as a category (not as a missing value)."""
    return pd.read_csv(source, keep_default_na=False, na_values=[""])


@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    """Return (models, metadata, residuals). Residuals may be empty."""
    meta_path = MODEL_DIR / "model_metadata.json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    models = {
        "final": joblib.load(MODEL_DIR / "final_model.joblib"),
        "comparison": joblib.load(MODEL_DIR / "comparison_model.joblib"),
    }

    # Training residuals (in-sample), used only to offer other interval levels and
    # the probability of falling under a yield threshold. Optional.
    residuals: dict[str, np.ndarray] = {}
    try:
        cleaned = read_csv_keep_none(OUTPUT_DIR / "cleaned_dataset.csv")
        with open(OUTPUT_DIR / "split_indices.json", encoding="utf-8") as f:
            split = json.load(f)
        train = cleaned.loc[split["train_index"]]
        x_train, y_train = train[meta["features"]], train[meta["target"]].to_numpy()
        for role, model in models.items():
            residuals[role] = y_train - model.predict(x_train)
    except Exception:  # missing files: fall back to the stored 90% interval only
        residuals = {}
    return models, meta, residuals


# --------------------------------------------------------------------------- logic
def prepare_frame(raw: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, list[str]]:
    """Align user data with the training features. Returns (frame, missing columns)."""
    data = raw.copy()
    if "sowing_doy" not in data.columns and "sowing_date" in data.columns:
        data["sowing_doy"] = pd.to_datetime(data["sowing_date"], errors="coerce").dt.dayofyear
    missing_cols = [c for c in meta["features"] if c not in data.columns]
    for col in missing_cols:
        data[col] = np.nan
    frame = data[meta["features"]].copy()
    for col in meta["numeric_features"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame, missing_cols


def issue_counts(frame: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Per-row counts of out-of-range values, unknown categories and missing values."""
    n = len(frame)
    out_of_range = np.zeros(n, dtype=int)
    unknown = np.zeros(n, dtype=int)
    missing = np.zeros(n, dtype=int)
    for col in meta["numeric_features"]:
        lo, hi = meta["numeric_ranges"][col]["min"], meta["numeric_ranges"][col]["max"]
        values = frame[col]
        out_of_range += ((values < lo) | (values > hi)).fillna(False).to_numpy(dtype=int)
        missing += values.isna().to_numpy(dtype=int)
    for col in meta["categorical_features"]:
        values = frame[col]
        unknown += (values.notna() & ~values.isin(meta["categorical_levels"][col])).to_numpy(dtype=int)
        missing += values.isna().to_numpy(dtype=int)
    return pd.DataFrame(
        {"out_of_range": out_of_range, "unknown_category": unknown, "missing_values": missing},
        index=frame.index,
    )


def describe_issues(row: pd.Series, meta: dict) -> list[str]:
    """Human-readable warnings for one input row."""
    notes = []
    for col in meta["numeric_features"]:
        rng = meta["numeric_ranges"][col]
        value = row[col]
        if pd.isna(value):
            notes.append(f"{col} is missing: it will be replaced by the training median.")
        elif value < rng["min"] or value > rng["max"]:
            notes.append(f"{col} = {value:g} is outside the training range "
                         f"[{rng['min']:.2f}, {rng['max']:.2f}]: the prediction is an extrapolation.")
    for col in meta["categorical_features"]:
        value = row[col]
        if pd.isna(value):
            notes.append(f"{col} is missing: it will be replaced by the most frequent training level.")
        elif value not in meta["categorical_levels"][col]:
            notes.append(f"{col} = '{value}' was never seen in training "
                         f"(known levels: {', '.join(meta['categorical_levels'][col])}).")
    return notes


def interval_offsets(role: str, level: float, meta: dict, residuals: dict) -> tuple[float, float, float]:
    """(lower offset, upper offset, level actually used) for the prediction interval."""
    stored = meta["prediction_interval"]
    if role not in residuals or abs(level - stored["level"]) < 1e-9:
        lo, hi = stored["offsets"][role]
        return float(lo), float(hi), float(stored["level"])
    alpha = (1 - level) / 2
    return (float(np.quantile(residuals[role], alpha)),
            float(np.quantile(residuals[role], 1 - alpha)), float(level))


def probability_below(role: str, prediction: float, threshold: float, residuals: dict):
    """Empirical probability that the true yield is below `threshold` (None if unavailable)."""
    if role not in residuals:
        return None
    return float(np.mean(prediction + residuals[role] < threshold))


def predict_table(frame: pd.DataFrame, roles: list[str], models: dict, meta: dict,
                  residuals: dict, level: float) -> pd.DataFrame:
    """Predictions and intervals for every row and selected role."""
    result = pd.DataFrame(index=frame.index)
    for role in roles:
        pred = models[role].predict(frame)
        lo, hi, _ = interval_offsets(role, level, meta, residuals)
        result[f"{role}_prediction"] = pred
        result[f"{role}_lower"] = pred + lo
        result[f"{role}_upper"] = pred + hi
    return result


def template_csv(meta: dict) -> bytes:
    cols = [c for c in meta["features"] if c != "sowing_doy"] + ["sowing_date"]
    example = {}
    for col in meta["numeric_features"]:
        if col != "sowing_doy":
            example[col] = round(meta["numeric_ranges"][col]["median"], 2)
    for col in meta["categorical_features"]:
        example[col] = meta["categorical_levels"][col][0]
    example["sowing_date"] = "2024-02-15"
    return pd.DataFrame([example])[cols].to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------- UI helpers
def warning_banner(meta: dict) -> None:
    st.error(meta["scientific_warning"], icon="⚠️")
    if str(meta["final_model"]).startswith("Dummy"):
        st.info(
            "The final model is the **mean baseline**: it returns the same value for every farm, "
            "whatever the inputs. This is the honest result of the study, since no tested model "
            "predicted yield better than the average."
        )


def show_prediction_cards(roles, models, meta, residuals, frame, level, threshold):
    row = frame.iloc[0]
    cols = st.columns(len(roles))
    for col, role in zip(cols, roles):
        pred = float(models[role].predict(frame)[0])
        lo, hi, used = interval_offsets(role, level, meta, residuals)
        with col:
            st.subheader(ROLE_LABEL[role])
            st.caption(meta[f"{role}_model"])
            st.metric("Predicted yield (kg/ha)", f"{pred:,.0f}")
            st.write(f"**{used:.0%} interval:** {pred + lo:,.0f} to {pred + hi:,.0f} kg/ha")
            prob = probability_below(role, pred, threshold, residuals)
            if prob is not None:
                st.write(f"**P(yield < {threshold:,.0f} kg/ha):** {prob:.0%}")
    if abs(level - meta["prediction_interval"]["level"]) > 1e-9 and not residuals:
        st.caption("Training files were not found, so the stored "
                   f"{meta['prediction_interval']['level']:.0%} interval is shown.")
    for note in describe_issues(row, meta):
        st.warning(note)


def single_tab(models, meta, residuals, roles, level, threshold):
    st.markdown('<div class="agri-section"><h2>Describe your farm</h2><p>Enter growing conditions to estimate crop yield in kg/ha.</p></div>', unsafe_allow_html=True)
    st.write("Describe a farm and press **Predict**. Fields show the training range as a hint; "
             "values outside it are accepted but trigger a warning.")
    with st.form("single_form"):
        values: dict = {}
        cols = st.columns(3)
        numeric = [c for c in meta["numeric_features"] if c != "sowing_doy"]
        for i, col in enumerate(numeric):
            rng = meta["numeric_ranges"][col]
            with cols[i % 3]:
                values[col] = st.number_input(
                    col, value=float(round(rng["median"], 3)), format="%.3f",
                    help=f"Training range: {rng['min']:.2f} to {rng['max']:.2f}")
        with cols[len(numeric) % 3]:
            sowing = st.date_input("sowing_date", value=dt.date(2024, 2, 15))
        cat_cols = st.columns(3)
        for i, col in enumerate(meta["categorical_features"]):
            with cat_cols[i % 3]:
                values[col] = st.selectbox(col, meta["categorical_levels"][col])
        submitted = st.form_submit_button("🌿 Predict crop yield", type="primary", use_container_width=True)
    if submitted:
        values["sowing_date"] = sowing.isoformat()
        frame, _ = prepare_frame(pd.DataFrame([values]), meta)
        show_prediction_cards(roles, models, meta, residuals, frame, level, threshold)


def batch_tab(models, meta, residuals, roles, level):
    st.markdown('<div class="agri-section"><h2>Analyze multiple farms</h2><p>Upload farm records and download the predicted yields.</p></div>', unsafe_allow_html=True)
    st.write("Upload a CSV with one farm per row. Required columns: "
             + ", ".join(f"`{c}`" for c in meta["features"] if c != "sowing_doy")
             + ", plus `sowing_date` (or `sowing_doy`). The text `None` is kept as a category.")
    st.download_button("Download a CSV template", template_csv(meta), "agriyield_template.csv", "text/csv")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return
    try:
        raw = read_csv_keep_none(upload)
    except Exception as exc:
        st.error(f"The file could not be read: {exc}")
        return
    if raw.empty:
        st.error("The file contains no rows.")
        return
    if len(raw) > MAX_BATCH_ROWS:
        st.error(f"Too many rows ({len(raw):,}); the limit is {MAX_BATCH_ROWS:,}.")
        return
    frame, missing_cols = prepare_frame(raw, meta)
    if missing_cols:
        st.warning("Missing columns (their values will be imputed): " + ", ".join(missing_cols))
    flags = issue_counts(frame, meta)
    preds = predict_table(frame, roles, models, meta, residuals, level)
    result = pd.concat([raw.reset_index(drop=True), preds.reset_index(drop=True),
                        flags.reset_index(drop=True)], axis=1)
    flagged = int((flags.sum(axis=1) > 0).sum())
    st.success(f"{len(result):,} rows predicted; {flagged:,} row(s) have at least one warning "
               "(out-of-range value, unknown category or missing value).")
    st.dataframe(result.head(200))
    st.download_button("Download results (CSV)", result.to_csv(index=False).encode("utf-8"),
                       "agriyield_predictions.csv", "text/csv")


def about_tab(meta):
    st.markdown('<div class="agri-section"><h2>Behind the predictions</h2><p>Explore model performance, uncertainty and limitations.</p></div>', unsafe_allow_html=True)
    st.subheader("What this model is")
    st.write(
        f"- **Final model:** {meta['final_model']}\n"
        f"- **Comparison model:** {meta['comparison_model']}\n"
        f"- **Target:** {meta['target']} ({meta['target_unit']})\n"
        f"- **Features ({len(meta['features'])}):** {', '.join(meta['features'])}\n"
        f"- **Training target:** mean {meta['train_target']['mean']:,.0f}, "
        f"std {meta['train_target']['std']:,.0f}, range "
        f"{meta['train_target']['min']:,.0f} to {meta['train_target']['max']:,.0f} kg/ha"
    )
    st.subheader("Cross-validation (training set, 15 folds)")
    cv_rows = []
    for role in ("final", "comparison"):
        cv = meta["cv"][role]
        cv_rows.append({"role": ROLE_LABEL[role], "model": meta[f"{role}_model"],
                        "RMSE": cv["cv_rmse_mean"], "RMSE std": cv["cv_rmse_std"],
                        "MAE": cv["cv_mae_mean"], "R2": cv["cv_r2_mean"]})
    st.dataframe(pd.DataFrame(cv_rows).round(3), hide_index=True)
    st.subheader("Test set (used once)")
    test_rows = []
    for role in ("final", "comparison"):
        t = meta["test"][role]
        for metric in ("rmse", "mae", "r2"):
            lo, hi = t["ci95"][metric]
            test_rows.append({"role": ROLE_LABEL[role], "model": t["model"], "metric": metric.upper(),
                              "value": t["metrics"][metric], "95% CI low": lo, "95% CI high": hi})
        st.caption(f"{ROLE_LABEL[role]}: empirical prediction-interval coverage on the test set = "
                   f"{t['interval_coverage']:.0%} (target {meta['prediction_interval']['level']:.0%}).")
    st.dataframe(pd.DataFrame(test_rows).round(3), hide_index=True)
    st.subheader("How to read these numbers")
    st.markdown(
        "- A model that predicts the **average yield** has an R2 of about 0; a model worse than that has a negative R2.\n"
        "- Differences between the two models are far smaller than the confidence intervals: "
        "they should be read as a **tie**, not as an improvement.\n"
        "- The prediction interval is calibrated but very wide: it spans almost the whole range of yields seen in training.\n"
        "- The **yield alert threshold** in the sidebar is the regression counterpart of a decision threshold: it gives the "
        "empirical probability that the true yield falls below the chosen value, computed from training residuals."
    )
    st.caption(f"Built with Python {meta['versions']['python']}, scikit-learn {meta['versions']['scikit-learn']}, "
               f"pandas {meta['versions']['pandas']}. Created {meta['created']}.")


# --------------------------------------------------------------------------- main

def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap');
    [data-testid="stAppViewContainer"]{background:linear-gradient(145deg,#f1f8f3,#ffffff 52%,#eff7f4);color:#183b31;font-family:'DM Sans',sans-serif}
    [data-testid="block-container"]{max-width:1240px;padding-top:1.6rem;padding-bottom:3rem}
    h1,h2,h3{font-family:'Outfit',sans-serif!important;letter-spacing:-.5px}
    [data-testid="stSidebar"]{background:#102e29;border-right:1px solid #31564b}
    [data-testid="stSidebar"] *{color:#e9f8f0}
    [data-testid="stSidebar"] [data-baseweb="radio"] label{color:#e9f8f0}
    .agri-brand{font:800 24px 'Outfit',sans-serif;color:#fff;margin:12px 0 25px}
    .agri-hero{position:relative;overflow:hidden;border-radius:24px;padding:43px 45px;margin:8px 0 24px;background:radial-gradient(circle at 84% 30%,#337a56,transparent 38%),linear-gradient(115deg,#123b32,#174a3b 62%,#295c42);box-shadow:0 20px 44px #183b3124;color:white}
    .agri-hero:after{content:'🌾';position:absolute;right:7%;top:3%;font-size:145px;opacity:.25;transform:rotate(-15deg);pointer-events:none}
    .agri-kicker{font-size:12px;letter-spacing:2px;font-weight:800;color:#b4f2bd;margin-bottom:15px}
    .agri-title{font:800 clamp(30px,4vw,52px)/1.08 'Outfit',sans-serif;letter-spacing:-1.5px;color:white;margin:0 0 15px;max-width:670px}
    .agri-sub{max-width:570px;color:#d1e9db;font-size:15px;line-height:1.75;margin:0}
    .agri-pills{display:flex;flex-wrap:wrap;gap:9px;margin-top:25px}
    .agri-pills span{border:1px solid #ffffff50;background:#ffffff14;padding:7px 13px;border-radius:30px;font-size:12px;font-weight:700}
    .agri-section{margin:24px 0 14px}.agri-section h2{font-size:25px;margin:0;color:#173e32}.agri-section p{font-size:14px;color:#62796f;margin:5px 0}
    [data-testid="stTabs"] [data-baseweb="tab-list"]{gap:8px;background:#e4f0e8;padding:6px;border-radius:14px;margin-bottom:15px}
    [data-testid="stTabs"] button[role="tab"]{border-radius:10px;padding:10px 18px;font-weight:700;color:#526f61}
    [data-testid="stTabs"] button[aria-selected="true"]{background:white;color:#167b4f;box-shadow:0 3px 10px #173e3215}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"]{display:none}
    div.stButton button[kind="primary"],div[data-testid="stFormSubmitButton"] button[kind="primary"]{background:linear-gradient(110deg,#14945f,#0e806b);color:white;border:0;border-radius:12px;padding:12px 25px;font-weight:800;box-shadow:0 7px 20px #0d805b35}
    [data-testid="stMetric"]{background:#f4fbf5;padding:20px;border:1px solid #dbece1;border-radius:15px}
    [data-testid="stMetricValue"]{color:#117950;font-family:'Outfit',sans-serif}
    [data-testid="stAlert"]{border-radius:12px}
    [data-testid="stForm"]{border:1px solid #dcebe0;border-radius:20px;background:#ffffffdd;padding:24px;box-shadow:0 8px 25px #193b3210}
    [data-testid="stNumberInput"] input,[data-testid="stSelectbox"]>div>div{border-radius:10px}
    .agri-footer{text-align:center;color:#819b8c;font-size:12px;padding:20px 0}
    @media(max-width:700px){.agri-hero{padding:28px 22px}.agri-hero:after{font-size:80px;right:-8%;top:22%}[data-testid="block-container"]{padding-left:1rem;padding-right:1rem}[data-testid="stTabs"] button[role="tab"]{padding:8px;font-size:12px}}
    </style>
    """, unsafe_allow_html=True)

def main() -> None:
    st.set_page_config(page_title="AgriYield Predictor", page_icon="🌾", layout="wide")
    apply_theme()
    st.markdown("""<div class="agri-hero"><div class="agri-kicker">AGRIYIELD / SMART FARMING INTELLIGENCE</div><h1 class="agri-title">Grow smarter.<br>Predict with confidence.</h1><p class="agri-sub">Explore crop yield estimates based on farm conditions, compare models and analyze multiple farms from one dashboard.</p><div class="agri-pills"><span>🌱 Crop yield estimates</span><span>📊 Model comparison</span><span>📁 Batch analysis</span></div></div>""", unsafe_allow_html=True)

    try:
        models, meta, residuals = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Model files not found ({exc.filename}). Run the notebook "
                 "`Smart_Farming_Crop_Yield_ML.ipynb` from top to bottom so that it creates the `models/` "
                 "and `outputs/` folders next to `app.py`.")
        st.stop()

    warning_banner(meta)

    st.sidebar.markdown('<div class="agri-brand">🌾 AgriYield</div>', unsafe_allow_html=True)
    st.sidebar.header("⚙️ Prediction settings")
    choice = st.sidebar.radio("Model(s) to show", ["Both", "Final model", "Comparison model"])
    roles = {"Both": ["final", "comparison"], "Final model": ["final"],
             "Comparison model": ["comparison"]}[choice]
    stored_level = meta["prediction_interval"]["level"]
    if residuals:
        level = st.sidebar.slider("Prediction interval level", 0.50, 0.95, float(stored_level), 0.05)
    else:
        level = stored_level
        st.sidebar.caption(f"Interval level fixed at {stored_level:.0%} "
                           "(training files not found in outputs/).")
    threshold = st.sidebar.number_input(
        "Yield alert threshold (kg/ha)", value=3000.0, step=100.0,
        help="Shows the empirical probability that the true yield is below this value.")
    st.sidebar.markdown("---")
    st.sidebar.caption("Regression models have no classification threshold: the interval level and the "
                       "yield alert threshold play that role here.")

    tab_single, tab_batch, tab_about = st.tabs(["🌱  Farm prediction", "📁  Batch analysis", "📊  Model insights"])
    with tab_single:
        single_tab(models, meta, residuals, roles, level, threshold)
    with tab_batch:
        batch_tab(models, meta, residuals, roles, level)
    with tab_about:
        about_tab(meta)

    st.divider()
    st.caption(meta["scientific_warning"])
    st.markdown('<div class="agri-footer">AGRIYIELD · Educational crop-yield estimates, not guaranteed harvest outcomes.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
