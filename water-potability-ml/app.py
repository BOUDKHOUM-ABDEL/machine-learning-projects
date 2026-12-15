"""
Water Potability Predictor - Streamlit application.

Loads the model exported by the notebook (models/final_model.joblib and
models/model_metadata.json) and offers:
  1. a single-sample prediction form,
  2. a batch prediction tool (CSV upload / download),
  3. an "About the model" page with the recorded test metrics.

Run with:  streamlit run app.py

Research and learning prototype. NOT a substitute for laboratory analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "final_model.joblib"
META_PATH = APP_DIR / "models" / "model_metadata.json"

# Input description for each measurement.
#   default  : median of the training data
#   train_min / train_max : range observed in the training data
#   min / max : physical bounds accepted by the form
FEATURE_SPECS = {
    "ph": {"label": "pH", "default": 7.04, "train_min": 0.23, "train_max": 13.54,
           "min": 0.0, "max": 14.0, "step": 0.1},
    "Hardness": {"label": "Hardness", "default": 196.93, "train_min": 47.43, "train_max": 323.12,
                 "min": 0.0, "max": 500.0, "step": 1.0},
    "Solids": {"label": "Solids (total dissolved solids)", "default": 20866.34, "train_min": 320.94,
               "train_max": 61227.20, "min": 0.0, "max": 100000.0, "step": 100.0},
    "Chloramines": {"label": "Chloramines", "default": 7.12, "train_min": 0.35, "train_max": 13.04,
                    "min": 0.0, "max": 20.0, "step": 0.1},
    "Sulfate": {"label": "Sulfate", "default": 333.07, "train_min": 129.00, "train_max": 481.03,
                "min": 0.0, "max": 800.0, "step": 1.0},
    "Conductivity": {"label": "Conductivity", "default": 424.94, "train_min": 181.48,
                     "train_max": 753.34, "min": 0.0, "max": 1500.0, "step": 1.0},
    "Organic_carbon": {"label": "Organic carbon", "default": 14.21, "train_min": 2.20,
                       "train_max": 27.01, "min": 0.0, "max": 50.0, "step": 0.1},
    "Trihalomethanes": {"label": "Trihalomethanes", "default": 66.57, "train_min": 0.74,
                        "train_max": 124.00, "min": 0.0, "max": 200.0, "step": 0.5},
    "Turbidity": {"label": "Turbidity", "default": 3.97, "train_min": 1.49, "train_max": 6.74,
                  "min": 0.0, "max": 15.0, "step": 0.05},
}

WARNING_TEXT = (
    "Research and learning prototype trained on a limited dataset. "
    "It must NOT be used to decide whether real water is safe to drink. "
    "Only laboratory analysis and official standards can establish potability."
)

st.set_page_config(page_title="Water Potability Predictor", page_icon="💧", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load the fitted pipeline and its metadata (None, None if missing)."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


def predict_proba(model, features: list[str], frame: pd.DataFrame) -> np.ndarray:
    """Probability of the 'potable' class for each row (NaN are imputed by the pipeline)."""
    frame = frame.reindex(columns=features).astype(float)
    return model.predict_proba(frame)[:, 1]


def probability_bar(prob: float, threshold: float):
    fig, ax = plt.subplots(figsize=(7, 1.4))
    ax.barh(["P(potable)"], [prob])
    ax.axvline(threshold, color="red", linestyle="--", label=f"threshold = {threshold:.2f}")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Estimated probability of potability", fontsize=10)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Load model
# --------------------------------------------------------------------------- #
model, meta = load_artifacts()

st.title("💧 Water Potability Predictor")
st.warning(WARNING_TEXT, icon="⚠️")

if model is None:
    st.error(
        "Model files not found. Run the notebook first (Sections 15.1 and 15.2) so that "
        "`models/final_model.joblib` and `models/model_metadata.json` exist next to `app.py`."
    )
    st.stop()

FEATURES = meta["features"]
MODEL_THRESHOLD = float(meta["threshold"])

# --------------------------------------------------------------------------- #
# Sidebar: decision threshold
# --------------------------------------------------------------------------- #
st.sidebar.header("Decision threshold")
mode = st.sidebar.radio(
    "Threshold mode",
    [f"Model default ({MODEL_THRESHOLD:.2f})", "Cautious (0.50)", "Custom"],
    help="The probability above which a sample is labelled 'potable'.",
)
if mode.startswith("Model default"):
    threshold = MODEL_THRESHOLD
elif mode.startswith("Cautious"):
    threshold = 0.50
else:
    threshold = st.sidebar.slider("Custom threshold", 0.05, 0.95, MODEL_THRESHOLD, 0.01)

st.sidebar.caption(
    "A **higher** threshold labels fewer samples as potable: higher precision, lower recall. "
    "For a safety-related use, a higher threshold is the more cautious choice. "
    f"The default ({MODEL_THRESHOLD:.2f}) maximizes F1 and favors recall."
)

trained_version = meta.get("sklearn_version")
if trained_version and trained_version != sklearn.__version__:
    st.sidebar.warning(
        f"Model trained with scikit-learn {trained_version}, but {sklearn.__version__} is installed. "
        "Predictions may fail or differ. Install the same version."
    )

tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch (CSV)", "About the model"])

# --------------------------------------------------------------------------- #
# Tab 1: single prediction
# --------------------------------------------------------------------------- #
with tab_single:
    st.subheader("Enter the water measurements")
    st.caption("Default values are the medians of the training data. "
               "Leave a measurement out by selecting it in the list below the form fields.")

    with st.form("single_form"):
        values = {}
        columns = st.columns(3)
        for i, name in enumerate(FEATURES):
            spec = FEATURE_SPECS.get(name)
            if spec is None:
                continue
            with columns[i % 3]:
                values[name] = st.number_input(
                    spec["label"],
                    min_value=spec["min"],
                    max_value=spec["max"],
                    value=spec["default"],
                    step=spec["step"],
                    help=f"Training range: {spec['train_min']} to {spec['train_max']}",
                )
        unknown = st.multiselect(
            "Measurements not available (treated as missing and imputed with the training median)",
            options=[n for n in FEATURES if n in FEATURE_SPECS],
            format_func=lambda n: FEATURE_SPECS[n]["label"],
        )
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = {n: (np.nan if n in unknown else values[n]) for n in values}
        sample = pd.DataFrame([row])
        prob = float(predict_proba(model, FEATURES, sample)[0])
        is_potable = prob >= threshold

        out_of_range = [
            FEATURE_SPECS[n]["label"] for n in values
            if n not in unknown
            and not (FEATURE_SPECS[n]["train_min"] <= values[n] <= FEATURE_SPECS[n]["train_max"])
        ]

        left, right = st.columns([1, 2])
        with left:
            st.metric("Estimated probability of potability", f"{prob:.1%}")
            st.metric("Decision threshold", f"{threshold:.0%}")
            if is_potable:
                st.success("Model estimate: **POTABLE**")
            else:
                st.error("Model estimate: **NOT POTABLE**")
        with right:
            st.pyplot(probability_bar(prob, threshold))

        if unknown:
            st.info(f"{len(unknown)} missing measurement(s) were imputed: "
                    + ", ".join(FEATURE_SPECS[n]["label"] for n in unknown))
        if out_of_range:
            st.warning("Outside the range seen during training (the model extrapolates): "
                       + ", ".join(out_of_range))

        tm = meta.get("test_metrics", {})
        if "roc_auc" in tm:
            st.caption(
                f"Reminder: on held-out data this model reached a ROC-AUC of {tm['roc_auc']:.2f} "
                "(0.5 = random guessing). Treat this result as a rough indication only."
            )

# --------------------------------------------------------------------------- #
# Tab 2: batch prediction
# --------------------------------------------------------------------------- #
with tab_batch:
    st.subheader("Predict from a CSV file")
    st.write(
        "Upload a CSV with these columns: "
        + ", ".join(f"`{f}`" for f in FEATURES)
        + ". Missing cells are allowed (they are imputed). Extra columns are kept; "
          "an optional `Potability` column (0/1) enables a quick evaluation."
    )
    st.download_button(
        "Download an empty template",
        data=pd.DataFrame(columns=FEATURES).to_csv(index=False).encode("utf-8"),
        file_name="water_samples_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception as exc:  # unreadable file
            st.error(f"Could not read the file: {exc}")
            data = None

        if data is not None:
            missing_cols = [f for f in FEATURES if f not in data.columns]
            if missing_cols:
                st.error("Missing required column(s): " + ", ".join(missing_cols))
            else:
                features_df = data[FEATURES].apply(pd.to_numeric, errors="coerce")
                probs = predict_proba(model, FEATURES, features_df)

                result = data.copy()
                result["proba_potable"] = probs.round(4)
                result["prediction"] = np.where(probs >= threshold, "Potable", "Not potable")

                n_pot = int((probs >= threshold).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Samples", len(result))
                c2.metric("Predicted potable", n_pot)
                c3.metric("Predicted not potable", len(result) - n_pot)

                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "Download predictions (CSV)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="water_potability_predictions.csv",
                    mime="text/csv",
                )

                if "Potability" in data.columns:
                    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

                    truth = pd.to_numeric(data["Potability"], errors="coerce")
                    mask = truth.isin([0, 1])
                    if mask.sum() > 0 and truth[mask].nunique() == 2:
                        st.markdown("**Quick evaluation on the labelled rows**")
                        e1, e2 = st.columns(2)
                        e1.metric("ROC-AUC", f"{roc_auc_score(truth[mask], probs[mask.values]):.3f}")
                        e2.metric("Balanced accuracy",
                                  f"{balanced_accuracy_score(truth[mask], (probs[mask.values] >= threshold).astype(int)):.3f}")
                        st.caption("If these rows were part of the training data, the scores are optimistic.")

# --------------------------------------------------------------------------- #
# Tab 3: about
# --------------------------------------------------------------------------- #
with tab_about:
    st.subheader("About the model")
    st.write(f"**Model:** {meta.get('model_name', 'n/a')}")
    st.write(f"**Default decision threshold:** {MODEL_THRESHOLD:.2f} "
             f"(objective: {meta.get('threshold_objective', 'n/a')}, chosen on out-of-fold training predictions)")
    st.write(f"**Training / test rows:** {meta.get('train_size', 'n/a')} / {meta.get('test_size', 'n/a')}")
    st.write(f"**Created (UTC):** {meta.get('created_utc', 'n/a')}  |  "
             f"**scikit-learn:** {meta.get('sklearn_version', 'n/a')}  |  "
             f"**Python:** {meta.get('python_version', 'n/a')}")

    tm = meta.get("test_metrics", {})
    if tm:
        st.markdown("#### Held-out test results (recorded by the notebook)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC", f"{tm.get('roc_auc', float('nan')):.3f}")
        m2.metric("PR-AUC", f"{tm.get('pr_auc', float('nan')):.3f}")
        m3.metric("Balanced accuracy", f"{tm.get('balanced_accuracy', float('nan')):.3f}")
        m4.metric("F1", f"{tm.get('f1', float('nan')):.3f}")

        ci = tm.get("roc_auc_ci95")
        if ci:
            st.caption(f"ROC-AUC 95% bootstrap interval: {ci[0]:.3f} to {ci[1]:.3f}")

        st.table(pd.DataFrame({
            "metric": ["accuracy", "precision", "recall", "majority-class accuracy"],
            "value": [tm.get("accuracy"), tm.get("precision"), tm.get("recall"),
                      tm.get("majority_baseline_accuracy")],
        }).set_index("metric").round(4))

    st.markdown("#### Best hyperparameters")
    st.json(meta.get("best_params", {}))

    st.markdown("#### How to read the results")
    st.write(
        "- A ROC-AUC of 0.5 is random guessing; this model is above that, but only moderately.\n"
        "- At the default threshold the model favors recall: many samples labelled potable are not.\n"
        "- Raising the threshold (sidebar) increases precision at the cost of recall.\n"
        "- The inputs are nine physico-chemical measurements only; no biological contaminants."
    )
    st.warning(WARNING_TEXT, icon="⚠️")
