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
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        values["sowing_date"] = sowing.isoformat()
        frame, _ = prepare_frame(pd.DataFrame([values]), meta)
        show_prediction_cards(roles, models, meta, residuals, frame, level, threshold)


def batch_tab(models, meta, residuals, roles, level):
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
def main() -> None:
    st.set_page_config(page_title="AgriYield Predictor", page_icon="🌾", layout="wide")
    st.title("🌾 AgriYield Predictor")
    st.caption("Educational demonstration - crop yield (kg per hectare) from farm conditions")

    try:
        models, meta, residuals = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Model files not found ({exc.filename}). Run the notebook "
                 "`Smart_Farming_Crop_Yield_ML.ipynb` from top to bottom so that it creates the `models/` "
                 "and `outputs/` folders next to `app.py`.")
        st.stop()

    warning_banner(meta)

    st.sidebar.header("Settings")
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

    tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch prediction", "About the model"])
    with tab_single:
        single_tab(models, meta, residuals, roles, level, threshold)
    with tab_batch:
        batch_tab(models, meta, residuals, roles, level)
    with tab_about:
        about_tab(meta)

    st.divider()
    st.caption(meta["scientific_warning"])


if __name__ == "__main__":
    main()
