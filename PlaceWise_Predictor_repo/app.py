"""PlaceWise Predictor: Streamlit application.

Loads the exported pipeline (models/placement_model.joblib) and its metadata
(models/model_metadata.json) produced by the notebook, and offers:

  * a single-student prediction form with an adjustable decision threshold,
  * a batch prediction tool for CSV files with a downloadable result,
  * an "About the model" tab with the real evaluation results and limits.

Run with:  streamlit run app.py

This is an educational tool. It must not be used to select, rank, advise or
reject real students.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "placement_model.joblib"
META_PATH = APP_DIR / "models" / "model_metadata.json"

SCIENTIFIC_WARNING = (
    "SCIENTIFIC WARNING. This is an educational model trained on a dataset of undocumented origin. "
    "It estimates a statistical association, not a cause. Its predictions are uncertain at the level of an "
    "individual student, and it must NOT be used to select, rank, advise or reject real students."
)

# Out-of-fold results on the TRAINING data for the tuned Logistic Regression (notebook section 11/12).
# They show what each decision threshold buys and costs; they are not test-set results.
REFERENCE_STRATEGIES = pd.DataFrame(
    [
        ("Default 0.5", 0.5000, 0.8392, 0.9520, 0.6721, 0.3501, 0.6511),
        ("Max F1 of Placed", 0.4856, 0.8366, 0.9560, 0.6813, 0.3350, 0.6455),
        ("Max balanced accuracy (exported)", 0.7294, 0.8957, 0.8223, 0.5100, 0.6590, 0.7406),
        ("Max F1 of Not Placed", 0.7252, 0.8948, 0.8272, 0.5149, 0.6535, 0.7403),
        ("Precision of Placed >= 0.90", 0.7542, 0.9002, 0.7917, 0.4808, 0.6873, 0.7395),
        ("Recall of Not Placed >= 0.70", 0.7659, 0.9024, 0.7763, 0.4681, 0.7011, 0.7387),
        ("Predict everyone Placed (trap)", 0.0089, 0.7808, 1.0000, 0.0, 0.0, 0.5000),
    ],
    columns=["Strategy", "Threshold", "Precision Placed", "Recall Placed",
             "Precision Not Placed", "Recall Not Placed", "Balanced accuracy"],
)

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (Placed)",
    "pr_auc_not_placed": "PR-AUC (Not Placed)",
    "balanced_acc": "Balanced accuracy",
    "accuracy": "Accuracy",
    "precision": "Precision (Placed)",
    "recall": "Recall (Placed)",
    "f1": "F1 (Placed)",
}


# --------------------------------------------------------------------------- logic (no UI)
def pretty(name: str) -> str:
    return name.replace("_", " ")


def feature_order(meta: dict) -> list[str]:
    return list(meta["features_used"])


def validate_profile(profile: dict, meta: dict) -> list[str]:
    """Return human-readable notes for values that are unusual or outside the training range."""
    notes = []
    for col, s in meta["schema"]["numeric"].items():
        v = profile[col]
        if v < s["min"] or v > s["max"]:
            notes.append(f"{pretty(col)} = {v} is OUTSIDE the range seen in training [{s['min']}, {s['max']}]: "
                         "the estimate is an extrapolation.")
        elif v < s["p01"] or v > s["p99"]:
            notes.append(f"{pretty(col)} = {v} is unusual: only about 2% of training students are beyond "
                         f"[{s['p01']:.2f}, {s['p99']:.2f}].")
    for col, levels in {**meta["schema"]["ordinal"], **meta["schema"]["nominal"]}.items():
        if profile[col] not in levels:
            notes.append(f"{pretty(col)} = {profile[col]!r} was never seen in training.")
    return notes


def predict_one(pipe, profile: dict, meta: dict) -> float:
    row = pd.DataFrame([{c: profile[c] for c in feature_order(meta)}])
    return float(pipe.predict_proba(row)[0, 1])


def decide(prob, threshold: float, meta: dict):
    prob = np.asarray(prob, dtype=float)
    return np.where(prob >= threshold, meta["positive_label"], meta["negative_label"])


def linear_contributions(pipe, profile: dict, meta: dict):
    """Contribution of each standardised numeric/ordinal input to the log-odds, relative to an average student.

    Only available when the final model is linear. Returns None otherwise.
    """
    model = pipe.named_steps.get("model")
    prep = pipe.named_steps.get("prep")
    if model is None or prep is None or not hasattr(model, "coef_"):
        return None
    row = pd.DataFrame([{c: profile[c] for c in feature_order(meta)}])
    x = np.asarray(prep.transform(row))[0]
    names = list(prep.get_feature_names_out())
    contrib = pd.Series(model.coef_[0] * x, index=names)
    scaled = set(meta["schema"]["numeric"]) | set(meta["schema"]["ordinal"])
    contrib = contrib[[n for n in contrib.index if n in scaled]]
    return contrib.sort_values(key=abs, ascending=False)


def prepare_batch(df_in: pd.DataFrame, meta: dict):
    """Validate an uploaded table. Returns (clean_frame, status, notes) or (None, missing_columns, None)."""
    cols = feature_order(meta)
    missing_cols = [c for c in cols if c not in df_in.columns]
    if missing_cols:
        return None, missing_cols, None

    work = df_in[cols].copy()
    n = len(work)
    severity = np.zeros(n, dtype=int)            # 0 ok, 2 outside training range, 3 invalid (no prediction)
    reasons = np.array([""] * n, dtype=object)

    def mark(mask, level, text):
        mask = np.asarray(mask, dtype=bool)
        severity[mask] = np.maximum(severity[mask], level)
        reasons[mask] = [r + text + "; " for r in reasons[mask]]

    for col, s in meta["schema"]["numeric"].items():
        vals = pd.to_numeric(work[col], errors="coerce")
        work[col] = vals
        invalid = vals.isna().to_numpy()
        mark(invalid, 3, f"{col} missing or not numeric")
        outside = ((vals < s["min"]) | (vals > s["max"])).fillna(False).to_numpy()
        mark(outside & ~invalid, 2, f"{col} outside training range [{s['min']}, {s['max']}]")

    for col, levels in {**meta["schema"]["ordinal"], **meta["schema"]["nominal"]}.items():
        text = work[col].astype("string").str.strip()
        work[col] = text
        bad = (~text.isin(levels)).fillna(True).to_numpy()
        mark(bad, 3, f"{col} missing or unseen category")

    status = np.select([severity == 3, severity == 2], ["invalid (not predicted)", "outside training range"], "ok")
    return work, status, reasons


def predict_batch(pipe, df_in: pd.DataFrame, meta: dict, threshold: float):
    work, status, reasons = prepare_batch(df_in, meta)
    if work is None:
        return None, status
    n = len(work)
    proba = np.full(n, np.nan)
    ok = np.array([s != "invalid (not predicted)" for s in status])
    if ok.any():
        proba[ok] = pipe.predict_proba(work.loc[ok, feature_order(meta)])[:, 1]
    out = df_in.copy()
    out["probability_placed"] = np.round(proba, 4)
    out["prediction"] = np.where(ok, decide(np.nan_to_num(proba), threshold, meta), "")
    out["data_check"] = status
    out["data_check_notes"] = [r.rstrip("; ") for r in reasons]
    return out, None


def template_frame(meta: dict) -> pd.DataFrame:
    row = {}
    for col, s in meta["schema"]["numeric"].items():
        row[col] = int(round(s["median"])) if s["integer"] else round(float(s["median"]), 2)
    for col, levels in meta["schema"]["ordinal"].items():
        row[col] = levels[len(levels) // 2]
    for col, levels in meta["schema"]["nominal"].items():
        row[col] = levels[0]
    return pd.DataFrame([row])[feature_order(meta)]


# --------------------------------------------------------------------------- UI
@st.cache_resource(show_spinner=False)
def load_artifacts():
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return pipe, meta


def sidebar_threshold(meta: dict) -> float:
    saved = float(meta["threshold"])
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = saved

    def _reset():
        st.session_state["threshold"] = saved

    st.sidebar.header("Decision threshold")
    st.sidebar.slider("Predict 'Placed' when the probability is at least", 0.05, 0.95,
                      step=0.005, key="threshold")
    st.sidebar.button(f"Reset to the exported value ({saved:.3f})", on_click=_reset)
    st.sidebar.caption(
        "A higher threshold labels fewer students 'Placed': more students at risk are caught, "
        "but more students who would be placed are flagged. The right value depends on the real cost of each error."
    )
    with st.sidebar.expander("What each threshold buys (training data, out-of-fold)"):
        st.dataframe(REFERENCE_STRATEGIES.set_index("Strategy").round(3), use_container_width=True)
    return float(st.session_state["threshold"])


def tab_single(pipe, meta, threshold):
    st.subheader("Single student")
    st.caption("Enter a profile. Sliders are limited to the range seen in training; unusual values are flagged.")
    schema = meta["schema"]
    values = {}
    with st.form("single_form"):
        cols = st.columns(3)
        i = 0
        for name, s in schema["numeric"].items():
            with cols[i % 3]:
                help_text = f"Typical range (1st to 99th percentile): {s['p01']:.2f} to {s['p99']:.2f}"
                if s["integer"]:
                    values[name] = st.slider(pretty(name), int(s["min"]), int(s["max"]),
                                             int(round(s["median"])), step=1, help=help_text)
                else:
                    values[name] = st.slider(pretty(name), float(s["min"]), float(s["max"]),
                                             float(round(s["median"], 2)), step=0.01, help=help_text)
            i += 1
        for name, levels in {**schema["ordinal"], **schema["nominal"]}.items():
            with cols[i % 3]:
                default = len(levels) // 2 if name in schema["ordinal"] else 0
                values[name] = st.selectbox(pretty(name), levels, index=default)
            i += 1
        submitted = st.form_submit_button("Estimate", type="primary")

    if submitted:
        st.session_state["last_profile"] = dict(values)
    profile = st.session_state.get("last_profile")
    if profile is None:
        st.info("Fill in the form and press Estimate.")
        return

    prob = predict_one(pipe, profile, meta)
    label = str(decide(prob, threshold, meta))
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated probability of placement", f"{prob:.1%}")
    c2.metric("Decision threshold", f"{threshold:.3f}")
    c3.metric("Prediction at this threshold", label)
    st.progress(min(max(prob, 0.0), 1.0))

    if abs(prob - threshold) < 0.05:
        st.info("The probability is close to the threshold: a small change of the inputs or of the threshold "
                "would change the prediction. Treat this case as undecided.")
    if label == meta["negative_label"]:
        st.warning("'Not Placed' here only means a lower estimated probability than the threshold. "
                   "Among students flagged this way in the test set, about half were in fact placed.")
    for note in validate_profile(profile, meta):
        st.warning(note)

    contrib = linear_contributions(pipe, profile, meta)
    if contrib is not None:
        with st.expander("Which inputs push the estimate up or down (linear model)"):
            top = contrib.head(10)
            st.bar_chart(top.rename(index=pretty))
            st.caption("Contribution to the log-odds of placement relative to an average student, "
                       "from the numeric and ordinal inputs. This describes the model, not causes.")


def tab_batch(pipe, meta, threshold):
    st.subheader("Batch prediction from a CSV file")
    st.caption("The file needs one row per student and these columns: " + ", ".join(feature_order(meta)))
    st.download_button("Download a CSV template", template_frame(meta).to_csv(index=False).encode("utf-8"),
                       file_name="placewise_template.csv", mime="text/csv")
    up = st.file_uploader("Upload a CSV file", type=["csv"])
    if up is None:
        return
    try:
        df_in = pd.read_csv(up)
    except Exception as exc:  # noqa: BLE001
        st.error(f"The file could not be read as CSV: {exc}")
        return
    if df_in.empty:
        st.error("The file has no rows.")
        return

    result, missing = predict_batch(pipe, df_in, meta, threshold)
    if result is None:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    n_invalid = int((result["data_check"] == "invalid (not predicted)").sum())
    n_outside = int((result["data_check"] == "outside training range").sum())
    n_placed = int((result["prediction"] == meta["positive_label"]).sum())
    n_not = int((result["prediction"] == meta["negative_label"]).sum())
    c = st.columns(5)
    c[0].metric("Rows", f"{len(result):,}")
    c[1].metric(f"Predicted {meta['positive_label']}", f"{n_placed:,}")
    c[2].metric(f"Predicted {meta['negative_label']}", f"{n_not:,}")
    c[3].metric("Outside training range", f"{n_outside:,}")
    c[4].metric("Invalid rows", f"{n_invalid:,}")
    if n_invalid:
        st.error(f"{n_invalid} row(s) have missing values or unseen categories and were not predicted.")
    if n_outside:
        st.warning(f"{n_outside} row(s) contain values outside the training range: their estimates are extrapolations.")

    st.dataframe(result.head(500), use_container_width=True)
    if len(result) > 500:
        st.caption("Only the first 500 rows are displayed; the download contains all rows.")
    st.download_button("Download predictions (CSV)", result.to_csv(index=False).encode("utf-8"),
                       file_name="placewise_predictions.csv", mime="text/csv", type="primary")


def tab_about(meta):
    st.subheader("About the model")
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"""
**Model:** {meta['model']} ({meta['model_class']})  
**Trained on:** {meta['training_rows']:,} students; **evaluated once on:** {meta['test_rows']:,} held-out students  
**Features ({len(meta['features_used'])}):** {', '.join(pretty(f) for f in meta['features_used'])}  
**Excluded on purpose:** the student identifier, four variables that describe the placement itself
(company tier, career field, placement mode, starting salary), a composite score that is an exact function of
the other columns, and Gender and Age (sensitive; no visible association with placement in this dataset).  
**Exported threshold:** {meta['threshold']:.4f} (strategy: {meta['threshold_strategy']})  
**Cross-validated ROC-AUC (tuned, optimistic):** {meta['cv_tuned_roc_auc']:.4f}  
**Created:** {meta['created_utc']}
"""
        )
    with right:
        rows = []
        for key, label in METRIC_LABELS.items():
            if key in meta["test_metrics"]:
                lo, hi = meta["test_metrics_ci95"][key]
                rows.append({"Metric": label, "Test estimate": round(meta["test_metrics"][key], 4),
                             "95% CI low": round(lo, 4), "95% CI high": round(hi, 4)})
        st.markdown("**Test-set performance at the exported threshold** (bootstrap 95% confidence intervals)")
        st.dataframe(pd.DataFrame(rows).set_index("Metric"), use_container_width=True)
        st.caption("Reference values for trivial rules: accuracy 0.781 (always 'Placed'), balanced accuracy 0.5, "
                   "ROC-AUC 0.5, PR-AUC 0.781 (Placed) and 0.219 (Not Placed).")

    st.markdown("#### How to read these numbers")
    st.markdown(
        "- **ROC-AUC** is the chance that a randomly chosen placed student gets a higher score than a randomly chosen "
        "student who was not placed. 0.5 means no skill.\n"
        "- At the exported threshold, **accuracy is not higher than the 'always Placed' rule**: the threshold trades "
        "accuracy for the ability to find students who are not placed (balanced accuracy 0.5 to about 0.73).\n"
        "- Among students flagged 'Not Placed', roughly half are in fact placed (precision about 0.50).\n"
        "- Several model families reached the same cross-validated level, so the limit comes from the information in "
        "the variables, not from the algorithm."
    )
    st.markdown("#### Limits and responsible use")
    st.markdown(
        "- The origin and collection method of the data are not documented; some columns look generated. "
        "Results describe this dataset and have not been validated on any other population.\n"
        "- The model captures association, not causes: a variable that predicts placement is not necessarily a lever.\n"
        "- Error rates are not equal across groups (for example by major), because a single threshold is applied to everyone.\n"
        "- Never use this tool for decisions about real people."
    )
    st.markdown("#### Decision threshold reference")
    st.dataframe(REFERENCE_STRATEGIES.set_index("Strategy").round(3), use_container_width=True)
    st.caption("Out-of-fold results on the training data. Library versions used for training: "
               + ", ".join(f"{k} {v}" for k, v in meta.get("versions", {}).items()))


def main():
    st.set_page_config(page_title="PlaceWise Predictor", page_icon=":mortar_board:", layout="wide")
    st.title("PlaceWise Predictor")
    st.caption("Estimating the probability that a student is placed, from pre-placement information.")
    st.warning(SCIENTIFIC_WARNING)

    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error("Model files not found. Copy 'placement_model.joblib' and 'model_metadata.json' from the notebook run "
                 "into the 'models' folder next to app.py, then reload this page.")
        st.stop()

    pipe, meta = load_artifacts()
    threshold = sidebar_threshold(meta)

    t1, t2, t3 = st.tabs(["Single prediction", "Batch prediction (CSV)", "About the model"])
    with t1:
        tab_single(pipe, meta, threshold)
    with t2:
        tab_batch(pipe, meta, threshold)
    with t3:
        tab_about(meta)

    st.divider()
    st.caption(SCIENTIFIC_WARNING)


if __name__ == "__main__":
    main()
