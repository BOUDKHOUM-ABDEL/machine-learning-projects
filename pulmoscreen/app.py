"""PulmoScreen: educational Streamlit app around the model trained in the notebook.

Run:  streamlit run app.py

The app needs the two files exported by section 15 of the notebook:
    pulmoscreen_model.joblib   and   pulmoscreen_metadata.json
placed in ./models/ or ./outputs/models/.

SCIENTIFIC WARNING: educational prototype trained on a very small self-reported survey.
It is NOT a medical device and must not be used to diagnose, rule out or screen for lung cancer.
"""
import io
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_DIRS = [APP_DIR / "models", APP_DIR / "outputs" / "models"]
MODEL_FILE = "pulmoscreen_model.joblib"
META_FILE = "pulmoscreen_metadata.json"

BINARY_TEXT = {"yes": 2, "y": 2, "true": 2, "2": 2, "no": 1, "n": 1, "false": 1, "1": 1}
GENDER_TEXT = {"m": "M", "male": "M", "man": "M", "f": "F", "female": "F", "woman": "F"}

st.set_page_config(page_title="PulmoScreen", page_icon="🫁", layout="wide")


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    for d in MODEL_DIRS:
        if (d / MODEL_FILE).exists() and (d / META_FILE).exists():
            model = joblib.load(d / MODEL_FILE)
            with open(d / META_FILE, encoding="utf-8") as f:
                meta = json.load(f)
            return model, meta, d
    return None, None, None


model, meta, model_dir = load_artifacts()

WARNING_TEXT = (meta or {}).get(
    "scientific_warning",
    "Educational prototype trained on a very small self-reported survey. It is NOT a medical device and must "
    "not be used to diagnose, rule out or screen for lung cancer.",
)

st.title("🫁 PulmoScreen")
st.error(f"**Scientific warning.** {WARNING_TEXT}", icon="⚠️")

if model is None:
    st.warning(
        "Model files not found. Run section 15 of the notebook (it writes `pulmoscreen_model.joblib` and "
        "`pulmoscreen_metadata.json` to `outputs/models/`) or copy those two files into a `models/` folder "
        "next to `app.py`, then reload this page."
    )
    st.stop()


# ----------------------------------------------------------------------------- helpers
FEATURES = meta["feature_order"]
BIN_FEATURES = meta["binary_features"]
NUM_FEATURES = meta["numeric_features"]
SCORE_TYPE = meta["score_type"]
META_THR = float(meta["threshold"]["value"])


def pretty(name):
    return name.replace("_", " ").capitalize()


def get_scores(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def normalize_columns(df):
    out = df.copy()
    out.columns = out.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True).str.upper()
    return out


def validate_batch(raw):
    """Return (clean_features, issues, warnings, ok_mask). Rows with an error are not scored."""
    df = normalize_columns(raw)
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        return None, {"columns": f"Missing columns: {', '.join(missing_cols)}"}, None, None

    clean = pd.DataFrame(index=df.index)
    issues = {i: [] for i in df.index}
    warns = {i: [] for i in df.index}

    for c in BIN_FEATURES:
        def conv(v, c=c):
            if pd.isna(v):
                return np.nan
            key = str(v).strip().lower()
            if key.endswith(".0"):
                key = key[:-2]
            return BINARY_TEXT.get(key, np.nan)
        clean[c] = df[c].map(conv)
        for i in df.index[clean[c].isna()]:
            issues[i].append(f"{c}: expected 1/2 or no/yes, got '{df.at[i, c]}'")

    def gconv(v):
        return GENDER_TEXT.get(str(v).strip().lower(), np.nan)
    clean["GENDER"] = df["GENDER"].map(gconv)
    for i in df.index[clean["GENDER"].isna()]:
        issues[i].append(f"GENDER: expected M/F, got '{df.at[i, 'GENDER']}'")

    for c in NUM_FEATURES:
        clean[c] = pd.to_numeric(df[c], errors="coerce")
        lo, hi = meta["training_ranges"][c]
        for i in df.index[clean[c].isna()]:
            issues[i].append(f"{c}: not a number ('{df.at[i, c]}')")
        for i in df.index[(clean[c] < lo) | (clean[c] > hi)]:
            warns[i].append(f"{c}={clean.at[i, c]:g} is outside the training range [{lo:.0f}, {hi:.0f}]: unreliable")

    clean = clean[FEATURES]
    ok = pd.Series({i: len(v) == 0 for i, v in issues.items()})
    return clean, issues, warns, ok


def decide(score, thr):
    return np.where(np.asarray(score) >= thr, "YES", "NO")


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Decision threshold")
if SCORE_TYPE == "probability":
    lo_t, hi_t, step_t = 0.01, 0.99, 0.01
else:
    lo_t, hi_t, step_t = -3.0, 3.0, 0.05
thr = st.sidebar.slider(
    "Predict YES when the score is at least",
    min_value=float(lo_t), max_value=float(hi_t),
    value=float(min(max(META_THR, lo_t), hi_t)), step=float(step_t),
    help="Lower threshold: more YES predictions (higher recall, lower specificity). Higher threshold: the opposite.",
)
st.sidebar.caption(
    f"Default from the notebook: {META_THR:.3f} (strategy: {meta['threshold']['strategy'].replace('_', ' ')}, "
    f"chosen on out-of-fold predictions)."
)
op = meta.get("oof_operating_point")
if op and abs(thr - META_THR) < 1e-9:
    st.sidebar.caption(
        f"Out-of-fold operating point at this threshold: recall {op['recall']:.2f}, specificity "
        f"{op['specificity']:.2f} (training data)."
    )
elif op:
    st.sidebar.caption("Performance at a different threshold is not shown: it was not evaluated in the notebook.")
st.sidebar.info(
    "The threshold is itself an estimate (the notebook shows it is unstable on this small dataset) and "
    "depends on the assumed cost of errors."
)

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch CSV prediction", "About the model"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Single prediction")
    st.caption("Answer each question (binary answers are coded 1 = no, 2 = yes in the dataset).")
    with st.form("single"):
        c1, c2 = st.columns(2)
        gender = c1.selectbox("Gender", meta.get("gender_values", ["F", "M"]))
        lo_a, hi_a = meta["training_ranges"]["AGE"]
        age = c2.number_input("Age", min_value=1, max_value=120, value=int(round((lo_a + hi_a) / 2)), step=1)
        cols = st.columns(3)
        answers = {}
        for k, feat in enumerate(BIN_FEATURES):
            answers[feat] = cols[k % 3].radio(pretty(feat), ["No", "Yes"], horizontal=True, key=f"f_{feat}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = {"GENDER": gender, "AGE": age}
        row.update({f: (2 if v == "Yes" else 1) for f, v in answers.items()})
        X1 = pd.DataFrame([row])[FEATURES]

        if not (lo_a <= age <= hi_a):
            st.warning(f"Age {age} is outside the training range [{lo_a:.0f}, {hi_a:.0f}]: the prediction is unreliable.")
        n_yes = sum(1 for v in answers.values() if v == "Yes")
        score = float(get_scores(model, X1)[0])
        label = "YES" if score >= thr else "NO"

        m1, m2, m3 = st.columns(3)
        if hasattr(model, "predict_proba"):
            m1.metric("Model probability of YES", f"{score:.1%}")
            st.progress(min(max(int(score * 100), 0), 100))
        else:
            m1.metric("Model score", f"{score:.3f}")
        m2.metric("Threshold", f"{thr:.3f}")
        m3.metric("Predicted label", label)
        st.caption(f"{n_yes} of {len(BIN_FEATURES)} binary questions answered 'Yes'.")
        if label == "YES":
            st.info("The model output is at or above the threshold. This is not a diagnosis.")
        else:
            st.info("The model output is below the threshold. This does not mean the person is healthy.")
        st.warning(
            "The probability is a raw model output learned from a file where about 86 % of respondents are "
            "positive. It is **not** a clinical risk: in a real population lung cancer is much rarer."
        )

# ----------------------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Batch CSV prediction")
    st.markdown(
        "Upload a CSV with these columns (any order, case and spaces are normalised): "
        f"`{', '.join(FEATURES)}`. Binary columns accept `1`/`2` or `no`/`yes`; `GENDER` accepts `M`/`F`. "
        "A `LUNG_CANCER` column, if present, is ignored."
    )
    template = pd.DataFrame([{f: (60 if f == "AGE" else "M" if f == "GENDER" else 1) for f in FEATURES}])
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"),
                       file_name="pulmoscreen_template.csv", mime="text/csv")

    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            raw = None
        if raw is not None:
            clean, issues, warns, ok = validate_batch(raw)
            if clean is None:
                st.error(issues["columns"])
            else:
                n_ok = int(ok.sum())
                st.write(f"{len(raw)} rows read: **{n_ok} scored**, {len(raw) - n_ok} skipped because of invalid values, "
                         f"{sum(1 for v in warns.values() if v)} with out-of-range warnings.")
                result = normalize_columns(raw).copy()
                result["score"] = np.nan
                result["probability_yes"] = np.nan
                result["predicted_label"] = ""
                if n_ok:
                    sc = get_scores(model, clean[ok.values])
                    result.loc[ok.values, "score"] = sc
                    if hasattr(model, "predict_proba"):
                        result.loc[ok.values, "probability_yes"] = sc
                    result.loc[ok.values, "predicted_label"] = decide(sc, thr)
                result["threshold_used"] = thr
                result["issues_or_warnings"] = [
                    "; ".join(issues[i] + warns[i]) for i in result.index
                ]
                result.loc[~ok.values, "predicted_label"] = "NOT SCORED"
                if not hasattr(model, "predict_proba"):
                    result = result.drop(columns=["probability_yes"])
                st.dataframe(result, use_container_width=True)
                if n_ok:
                    counts = result["predicted_label"].value_counts()
                    st.write("Predicted labels:", ", ".join(f"{k}: {v}" for k, v in counts.items()))
                st.download_button("Download results (CSV)", result.to_csv(index=False).encode("utf-8"),
                                   file_name="pulmoscreen_predictions.csv", mime="text/csv")
                st.caption("Predictions are model outputs for an educational prototype, not diagnoses.")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.subheader("About the model")
    st.write(
        f"**Model:** {meta['model_name']} ({meta['estimator']}). Trained on {meta['n_train']} rows; "
        f"evaluated once on {meta['n_test']} held-out rows. Created {meta['created_utc']} (UTC)."
    )
    st.write(
        f"**Operating point:** threshold {META_THR:.3f}, strategy `{meta['threshold']['strategy']}` "
        f"(score type: {SCORE_TYPE})."
    )

    labels = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("bal_acc", "Balanced accuracy"),
              ("recall", "Recall (YES)"), ("specificity", "Specificity (NO)"), ("precision", "Precision (YES)"),
              ("f1", "F1 (YES)"), ("accuracy", "Accuracy")]
    rows = []
    for key, lab in labels:
        cv_m = meta["cv_metrics"].get(f"cv_{key}")
        cv_s = meta["cv_metrics"].get(f"cv_{key}_std")
        ci = meta["test_ci95"].get(key)
        rows.append({
            "Metric": lab,
            "Cross-validation (mean ± SD)": f"{cv_m:.3f} ± {cv_s:.3f}" if cv_m is not None else "",
            "Test (chosen threshold)": f"{meta['test_metrics'][key]:.3f}",
            "Test 95% bootstrap CI": f"{ci[0]:.3f} to {ci[1]:.3f}" if ci else "",
        })
    st.table(pd.DataFrame(rows).set_index("Metric"))
    st.caption(
        "Cross-validation metrics (other than ROC-AUC and PR-AUC) use the default 0.5 cut-off; test metrics use the "
        "chosen threshold. The test set contains very few NO cases, so its intervals are wide."
    )

    st.markdown("#### How to read these numbers")
    st.markdown(
        "- About 86 % of the training rows are YES: a model answering YES for everybody already scores high on "
        "accuracy and F1. Look at ROC-AUC, specificity and balanced accuracy.\n"
        "- Precision here would **not** carry over to a real population where lung cancer is rare.\n"
        "- The tuned model was not shown to beat simpler ones by more than the fold-to-fold noise."
    )

    st.markdown("#### Input variables")
    ftab = pd.DataFrame({
        "variable": FEATURES,
        "type": ["numeric" if f in NUM_FEATURES else "binary" if f in BIN_FEATURES else "categorical" for f in FEATURES],
        "accepted values": [
            f"{meta['training_ranges'][f][0]:.0f} to {meta['training_ranges'][f][1]:.0f} (training range)" if f in NUM_FEATURES
            else "1 = no, 2 = yes (assumed coding)" if f in BIN_FEATURES else ", ".join(meta.get("gender_values", []))
            for f in FEATURES],
    })
    st.dataframe(ftab, hide_index=True, use_container_width=True)

    st.markdown("#### Limitations")
    st.markdown(
        "- Very small, self-reported survey (not clinical data); the origin of the label is undocumented.\n"
        "- Unrealistic prevalence of positives; no external validation; probabilities are not calibrated.\n"
        "- The 1/2 coding of the binary answers is an assumption.\n"
        "- Weak signals for well-known risk factors (such as smoking) suggest the data may be simulated.\n"
        "- The decision threshold is an estimate and depends on the assumed cost of errors."
    )

    with st.expander("Technical details"):
        v = meta.get("versions", {})
        st.json({"hyperparameters": meta["hyperparameters"], "trained_with_versions": v})
        try:
            import sklearn
            if v.get("scikit-learn") and v["scikit-learn"] != sklearn.__version__:
                st.warning(f"scikit-learn {sklearn.__version__} is installed but the model was trained with "
                           f"{v['scikit-learn']}; install the same version to avoid incompatibilities.")
        except ImportError:
            pass
        st.caption(f"Running on Python {platform.python_version()}. Model loaded from {model_dir}.")

st.divider()
st.error(f"**Scientific warning.** {WARNING_TEXT}", icon="⚠️")
