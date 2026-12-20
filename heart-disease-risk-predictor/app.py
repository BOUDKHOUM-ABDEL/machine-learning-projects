"""Heart Disease Risk Predictor - Streamlit prototype.

EDUCATIONAL USE ONLY. Not a medical device. See the scientific warning displayed in the app.

Run:  streamlit run app.py
The app expects the files exported by the notebook (section 15):
    outputs/model/heart_disease_model.joblib
    outputs/model/model_metadata.json
Set the environment variable HEART_MODEL_DIR to use another folder.
"""
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(os.environ.get("HEART_MODEL_DIR", "outputs/model"))
MODEL_FILE = MODEL_DIR / "heart_disease_model.joblib"
META_FILE = MODEL_DIR / "model_metadata.json"
UNKNOWN = "(unknown)"
MAX_BATCH_ROWS = 50_000


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def load_artifacts(model_path: str, meta_path: str):
    model = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


# --------------------------------------------------------------------------- pure helpers (no Streamlit calls)
def coerce_types(df: pd.DataFrame, meta: dict):
    """Return (clean_df, notes_per_row). Numeric columns are converted; unparsable values become missing."""
    out = df.copy()
    notes = [[] for _ in range(len(out))]
    for c in meta["numeric_features"]:
        if c not in out.columns:
            continue
        before = out[c]
        converted = pd.to_numeric(before, errors="coerce")
        for i in np.where(before.notna().values & converted.isna().values)[0]:
            notes[i].append(f"{c}: '{before.iloc[i]}' is not a number (treated as missing)")
        out[c] = converted
    for c in meta["categorical_values"]:
        if c in out.columns:
            out[c] = out[c].astype("object").where(out[c].notna(), np.nan)
    return out, notes


def check_rows(df: pd.DataFrame, meta: dict, notes=None):
    """Out-of-range numeric values, unseen categories and missing numeric values, per row."""
    notes = notes if notes is not None else [[] for _ in range(len(df))]
    for c, r in meta["numeric_ranges"].items():
        col = df[c]
        for i in np.where(col.notna().values & ((col < r["min"]) | (col > r["max"])).values)[0]:
            notes[i].append(f"{c} = {col.iloc[i]:g} is outside the range seen in training [{r['min']:g}, {r['max']:g}]")
        for i in np.where(col.isna().values)[0]:
            notes[i].append(f"{c} is missing (will be replaced by the training median)")
    for c, allowed in meta["categorical_values"].items():
        col = df[c]
        bad = col.notna().values & ~col.isin(allowed).values
        for i in np.where(bad)[0]:
            notes[i].append(f"{c} = '{col.iloc[i]}' was never seen in training (allowed: {', '.join(map(str, allowed))})")
        own_category = c in meta.get("nominal_features_with_missing_category", [])
        for i in np.where(col.isna().values)[0]:
            notes[i].append(f"{c} is missing (" + ("treated as its own 'Missing' category)" if own_category
                                                     else "replaced by the most frequent training category)"))
    return notes


def score_dataframe(model, df: pd.DataFrame, meta: dict):
    X = df[meta["feature_order"]]
    return model.predict_proba(X)[:, 1]


def predict_table(model, df: pd.DataFrame, meta: dict, threshold: float):
    clean, notes = coerce_types(df, meta)
    notes = check_rows(clean, meta, notes)
    scores = score_dataframe(model, clean, meta)
    out = df.copy()
    out["risk_score"] = np.round(scores, 4)
    out["prediction"] = np.where(scores >= threshold, meta["positive_label"], meta["negative_label"])
    out["warnings"] = ["; ".join(n) for n in notes]
    return out


def default_record(meta: dict) -> dict:
    rec = {c: meta["numeric_ranges"][c]["median"] for c in meta["numeric_features"]}
    rec.update({c: meta["categorical_modes"][c] for c in meta["categorical_values"]})
    return rec


def skill_summary(meta: dict):
    """Does the held-out test evidence show any predictive skill? Computed from the exported metadata."""
    ci = meta.get("metrics_test_ci95", {})
    auc = meta.get("metrics_test", {}).get("roc_auc")
    lo, hi = (ci.get("roc_auc") or [None, None])
    if auc is None or lo is None:
        return None, "No test-set metrics found in the metadata."
    if lo <= 0.5:
        return False, (f"On the held-out test set the model reached ROC-AUC = {auc:.3f} (95% CI {lo:.3f} to {hi:.3f}); "
                       "the interval includes 0.5, the value of random guessing. The model has NO demonstrated predictive skill, "
                       "so the score and the Yes/No output below are not reliable risk estimates.")
    return True, (f"On the held-out test set the model reached ROC-AUC = {auc:.3f} (95% CI {lo:.3f} to {hi:.3f}). "
                  "Even so, check the effect size before any use; this is a research prototype.")


def sklearn_version_note(meta: dict):
    try:
        import sklearn
        trained = meta.get("versions", {}).get("scikit_learn")
        if trained and trained != sklearn.__version__:
            return (f"The model was trained with scikit-learn {trained} but this environment has {sklearn.__version__}. "
                    f"Install scikit-learn=={trained} to avoid errors or silent differences.")
    except Exception:
        pass
    return None


def template_csv(meta: dict) -> bytes:
    row = default_record(meta)
    return pd.DataFrame([row])[meta["feature_order"]].to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------- UI
def render_warning(meta):
    st.error("**SCIENTIFIC WARNING.** " + meta["scientific_warning"])


def tab_single(model, meta, threshold):
    st.subheader("Single prediction")
    st.caption("Enter the values of one individual. Values outside the range seen in training trigger a warning.")
    defaults = default_record(meta)
    values = {}
    with st.form("single_form"):
        st.markdown("**Numeric variables**")
        cols = st.columns(3)
        for k, c in enumerate(meta["numeric_features"]):
            r = meta["numeric_ranges"][c]
            step = 1.0 if (r["max"] - r["min"]) >= 50 else 0.1
            values[c] = cols[k % 3].number_input(
                c, value=float(round(defaults[c], 3)), step=step,
                help=f"Range seen in training: [{r['min']:g}, {r['max']:g}]")
        st.markdown("**Categorical variables**")
        cols = st.columns(3)
        for k, (c, allowed) in enumerate(meta["categorical_values"].items()):
            options = list(allowed) + [UNKNOWN]
            idx = options.index(defaults[c]) if defaults[c] in options else 0
            values[c] = cols[k % 3].selectbox(c, options, index=idx)
        submitted = st.form_submit_button("Compute score")
    if not submitted:
        return
    record = {c: (np.nan if v == UNKNOWN else v) for c, v in values.items()}
    result = predict_table(model, pd.DataFrame([record]), meta, threshold).iloc[0]
    score = float(result["risk_score"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Model score", f"{score:.3f}")
    c2.metric("Decision threshold", f"{threshold:.3f}")
    c3.metric("Model output", str(result["prediction"]))
    st.progress(float(min(max(score, 0.0), 1.0)))
    st.caption(f"For reference, the share of '{meta['positive_label']}' in the training data is {meta['prevalence_train']:.3f}. "
               "A score close to that value means the model gives the same answer as for an average person.")
    if result["warnings"]:
        for w in str(result["warnings"]).split("; "):
            st.warning(w)
    render_warning(meta)


def tab_batch(model, meta, threshold):
    st.subheader("Batch prediction (CSV)")
    st.caption(f"Upload a CSV with these columns: {', '.join(meta['feature_order'])}. Extra columns are ignored and kept in the output.")
    st.download_button("Download a CSV template", template_csv(meta), "heart_disease_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return
    if len(df) == 0:
        st.error("The file has no rows.")
        return
    if len(df) > MAX_BATCH_ROWS:
        st.error(f"Too many rows ({len(df):,}); the limit is {MAX_BATCH_ROWS:,}.")
        return
    missing_cols = [c for c in meta["feature_order"] if c not in df.columns]
    if missing_cols:
        st.error("Missing required columns: " + ", ".join(missing_cols))
        return
    out = predict_table(model, df, meta, threshold)
    n_warn = int((out["warnings"] != "").sum())
    n_pos = int((out["prediction"] == meta["positive_label"]).sum())
    a, b, c = st.columns(3)
    a.metric("Rows scored", f"{len(out):,}")
    b.metric(f"Predicted '{meta['positive_label']}'", f"{n_pos:,} ({n_pos / len(out):.1%})")
    c.metric("Rows with warnings", f"{n_warn:,}")
    st.dataframe(out.head(100))
    if len(out) > 100:
        st.caption("Preview of the first 100 rows; the download contains all rows.")
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                       "heart_disease_predictions.csv", "text/csv")
    render_warning(meta)


def tab_about(meta):
    st.subheader("About the model")
    st.markdown(f"**Model:** {meta['model_name']}  \n**Target:** {meta['target']} (positive class: {meta['positive_label']})  \n"
                f"**Training prevalence:** {meta['prevalence_train']:.3f}")
    st.markdown("**Hyperparameters**")
    st.json(meta["hyperparameters"])

    st.markdown("**Held-out test-set performance** (bootstrap 95% confidence intervals)")
    ci = meta.get("metrics_test_ci95", {})
    rows = []
    for k, v in meta.get("metrics_test", {}).items():
        lo, hi = ci.get(k, [None, None])
        rows.append({"metric": k, "estimate": round(v, 4),
                     "ci95_low": None if lo is None else round(lo, 4), "ci95_high": None if hi is None else round(hi, 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("References for a model with no skill: ROC-AUC = 0.5, PR-AUC = prevalence, balanced accuracy = 0.5. "
               "Precision, recall, F1 and balanced accuracy are given at the default decision threshold of this app.")
    if "permutation_test_p" in meta:
        st.write(f"Label-permutation test p-value (ROC-AUC): {meta['permutation_test_p']:.4f}")
    if "cv_tuned_mean" in meta:
        st.write(f"Cross-validated {meta.get('cv_primary_metric', 'score')} on the training set (tuned, optimistic): "
                 f"{meta['cv_tuned_mean']:.4f} +/- {meta['cv_tuned_std']:.4f}")

    st.markdown("**Decision thresholds (from out-of-fold predictions on the training set)**")
    th = pd.DataFrame({"strategy": list(meta["thresholds_all_strategies"]),
                       "threshold": [round(v, 4) for v in meta["thresholds_all_strategies"].values()]})
    st.dataframe(th, hide_index=True)
    st.caption(f"Default strategy: {meta['threshold_strategy']} (target recall {meta['target_recall']}, "
               f"cost of a missed case = {meta['cost_fn_over_fp']} x a false alarm; both are assumptions, not clinical values). "
               "When a model has no skill, a threshold chosen to reach a high recall simply labels most people positive.")

    st.markdown("**Limitations**")
    st.markdown("- The data have no documented origin and look simulated; conclusions cannot be transferred to real patients.\n"
                "- One train/test split; a different split would give slightly different numbers.\n"
                "- Thresholds rely on assumed costs, not on real clinical costs.\n"
                "- Out-of-range inputs are extrapolations and should not be trusted.")
    st.markdown("**Library versions used for training**")
    st.json(meta.get("versions", {}))
    render_warning(meta)


def main():
    st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="🫀", layout="wide")
    st.title("Heart Disease Risk Predictor")
    st.caption("Educational prototype built from the project notebook.")

    if not (MODEL_FILE.exists() and META_FILE.exists()):
        st.error(f"Model files not found in '{MODEL_DIR}'. Run the notebook (section 15) to create "
                 "heart_disease_model.joblib and model_metadata.json, or set HEART_MODEL_DIR.")
        st.stop()
    model, meta = load_artifacts(str(MODEL_FILE), str(META_FILE))

    render_warning(meta)
    has_skill, message = skill_summary(meta)
    (st.info if has_skill else st.warning)(message)
    note = sklearn_version_note(meta)
    if note:
        st.warning(note)

    with st.sidebar:
        st.header("Decision threshold")
        threshold = st.slider("Score at or above this value is labelled positive", 0.0, 1.0,
                              float(meta["decision_threshold"]), 0.005)
        st.caption(f"Default: {meta['decision_threshold']:.3f} (strategy: {meta['threshold_strategy']}). "
                   "Lowering it labels more people positive; raising it labels fewer.")
        st.caption("The threshold changes only the Yes/No label, not the score.")

    t1, t2, t3 = st.tabs(["Single prediction", "Batch (CSV)", "About the model"])
    with t1:
        tab_single(model, meta, threshold)
    with t2:
        tab_batch(model, meta, threshold)
    with t3:
        tab_about(meta)


if __name__ == "__main__":
    main()
