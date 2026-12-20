"""Anxiety Risk Screener: Streamlit demo of the final model.

Run:  streamlit run app.py
Needs models/final_model.joblib and models/model_metadata.json (written by the notebook, section 15).
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "final_model.joblib"
META_PATH = BASE / "models" / "model_metadata.json"

st.set_page_config(page_title="Anxiety Risk Screener", page_icon="🧠", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


if not (MODEL_PATH.exists() and META_PATH.exists()):
    st.error("Model files not found. Run the notebook (section 15) and copy `final_model.joblib` and "
             "`model_metadata.json` into the `models/` folder, then reload this page.")
    st.stop()

model, meta = load_artifacts()
FEATURES = meta["features"]
RANGES = meta["feature_ranges_train"]

st.title("🧠 " + meta.get("app_name", "Anxiety Risk Screener"))
st.warning("**Scientific warning.** " + meta["scientific_warning"])

if sklearn.__version__ != meta["versions"].get("scikit-learn"):
    st.info(f"The model was saved with scikit-learn {meta['versions'].get('scikit-learn')}; "
            f"you are running {sklearn.__version__}. Results may differ or loading may fail.")

with st.sidebar:
    st.header("Decision threshold")
    default_thr = float(meta["decision_threshold"])
    threshold = st.slider("Flag as High if probability ≥", 0.05, 0.95, default_thr, 0.01)
    st.caption(f"Saved threshold: {default_thr:.2f} ({meta['threshold_rule']}). "
               "A lower threshold finds more High records but raises false alarms; a higher one does the opposite.")
    if abs(threshold - default_thr) > 1e-9:
        st.caption("You changed the threshold: the performance figures in the *About* tab no longer apply.")


def out_of_range(row: dict) -> list:
    notes = []
    for f in FEATURES:
        r, v = RANGES[f], row[f]
        if pd.isna(v):
            continue
        if v < r["min"] or v > r["max"]:
            notes.append(f"{f} = {v:g} is outside the training range [{r['min']:g}, {r['max']:g}]")
    return notes


tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch CSV", "About the model"])

with tab1:
    st.subheader("Enter the values")
    cols = st.columns(3)
    values = {}
    for i, f in enumerate(FEATURES):
        r = RANGES[f]
        step = max((r["max"] - r["min"]) / 100, 0.01)
        values[f] = cols[i % 3].number_input(f, value=float(r["median"]), step=float(round(step, 2)),
                                             help=f"Training range: {r['min']:g} to {r['max']:g}")
    if st.button("Predict", type="primary"):
        prob = float(model.predict_proba(pd.DataFrame([values])[FEATURES])[0, 1])
        label = "High" if prob >= threshold else "Not high"
        c1, c2 = st.columns(2)
        c1.metric("Estimated probability of the High class", f"{prob:.1%}")
        c2.metric(f"Decision at threshold {threshold:.2f}", label)
        st.progress(min(max(prob, 0.0), 1.0))
        for note in out_of_range(values):
            st.warning("Out of range: " + note + ". The prediction is an extrapolation.")
        st.caption(f"In the training data {meta['training_prevalence_high']:.0%} of records were High, "
                   "so a probability near that level carries little information.")

with tab2:
    st.subheader("Predict from a CSV file")
    st.write("Required columns: " + ", ".join(f"`{f}`" for f in FEATURES) + ". Extra columns are kept and ignored.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
            n_nan = int(X.isna().any(axis=1).sum())
            if n_nan:
                st.warning(f"{n_nan} row(s) contain missing or non-numeric values; they are filled with the training median.")
            res = data.copy()
            res["probability_high"] = model.predict_proba(X)[:, 1]
            res["predicted_class"] = np.where(res["probability_high"] >= threshold, "High", "Not high")
            res["out_of_range"] = [", ".join(f for f in FEATURES if not pd.isna(row[f]) and
                                             (row[f] < RANGES[f]["min"] or row[f] > RANGES[f]["max"]))
                                   for _, row in X.iterrows()]
            n_oor = int((res["out_of_range"] != "").sum())
            if n_oor:
                st.warning(f"{n_oor} row(s) have values outside the training range (see `out_of_range`).")
            st.write(res["predicted_class"].value_counts().rename_axis("class").to_frame("rows"))
            st.dataframe(res, use_container_width=True)
            st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")

with tab3:
    st.subheader("About the model")
    st.write(f"**Model:** {meta['model_name']}  \n**Target:** `{meta['target']['definition']}` "
             f"(High = 1)  \n**Training rows:** {meta['training_rows']}, **test rows:** {meta['test_rows']}  \n"
             f"**Cross-validated ROC-AUC:** {meta['cv']['roc_auc_mean']:.3f} ± {meta['cv']['roc_auc_std']:.3f} "
             f"({meta['cv']['scheme']})")
    st.markdown("**Test-set performance** at the saved threshold, with bootstrap 95% confidence intervals "
                "and the score of a model that always predicts High:")
    rows = [{"metric": m, "estimate": v["estimate"], "95% CI": f"{v['ci_low']:.3f} to {v['ci_high']:.3f}",
             "always-High baseline": meta["test_baseline"][m]} for m, v in meta["test_metrics"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)
    st.markdown("**Training ranges used for out-of-range warnings:**")
    st.dataframe(pd.DataFrame(RANGES).T[["min", "p01", "median", "p99", "max"]].round(2), use_container_width=True)
    st.caption("Limitations: small sample, possibly synthetic data, associations measured at one time point, "
               "arbitrary cut-off at 8, no external validation.")
