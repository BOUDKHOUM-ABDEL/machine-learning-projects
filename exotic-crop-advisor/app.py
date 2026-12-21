"""Exotic Crop Advisor: Streamlit application.

Run with:  streamlit run app.py
Needs model/exotic_crop_model.joblib and model/model_metadata.json (created by the notebook, sections 15-16).
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import advisor

st.set_page_config(page_title="Exotic Crop Advisor", page_icon="🌱", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return advisor.load_artifacts()


@st.cache_data
def get_presets():
    return advisor.crop_presets()


def load_or_stop():
    try:
        return get_artifacts()
    except FileNotFoundError as exc:
        st.title("Exotic Crop Advisor")
        st.error(str(exc))
        st.stop()


def init_inputs(meta: dict) -> None:
    for col in meta["numeric_features"]:
        st.session_state.setdefault(f"in_{col}", float(round(meta["training_ranges"][col]["median"], 2)))
    st.session_state.setdefault("in_Soil_Type", meta["soil_types"][0])


def apply_preset(meta: dict, presets: dict) -> None:
    choice = st.session_state.get("preset", "Training medians (not a real plot)")
    if choice in presets:
        for col in meta["numeric_features"]:
            st.session_state[f"in_{col}"] = float(presets[choice][col])
        st.session_state["in_Soil_Type"] = presets[choice]["Soil_Type"]
    else:
        for col in meta["numeric_features"]:
            st.session_state[f"in_{col}"] = float(round(meta["training_ranges"][col]["median"], 2))
        st.session_state["in_Soil_Type"] = meta["soil_types"][0]


def show_warning_banner(meta: dict) -> None:
    st.warning("**Scientific warning.** " + meta.get("scientific_warning", advisor.FALLBACK_WARNING))


def tab_single(model, meta: dict, threshold: float) -> None:
    presets = get_presets()
    init_inputs(meta)
    st.subheader("Describe a plot")
    options = ["Training medians (not a real plot)"] + sorted(presets)
    st.selectbox(
        "Start from",
        options,
        key="preset",
        on_change=apply_preset,
        args=(meta, presets),
        help="Typical profile of a crop in the training data, to see how the model behaves. Edit any value afterwards.",
    )
    cols = st.columns(3)
    inputs = {}
    for i, col in enumerate(meta["numeric_features"]):
        rng = meta["training_ranges"][col]
        span = max(rng["max"] - rng["min"], 1e-9)
        step = float(f"{span / 200:.1g}") or 0.01
        inputs[col] = cols[i % 3].number_input(
            col, key=f"in_{col}", step=step, format="%.2f",
            help=f"Training range: {rng['min']:.4g} to {rng['max']:.4g}",
        )
    inputs["Soil_Type"] = cols[len(meta["numeric_features"]) % 3].selectbox("Soil_Type", meta["soil_types"], key="in_Soil_Type")

    row = pd.DataFrame([inputs])[meta["features"]]
    proba, is_proba = advisor.predict_scores(model, meta, row)
    ranked = advisor.top_k(meta, proba[0], 3)
    best_crop, best_p = ranked[0]

    st.divider()
    if best_p >= threshold:
        st.success(f"Most likely crop: **{best_crop}** (confidence {best_p:.1%}, threshold {threshold:.1%})")
    else:
        st.warning(
            f"**Uncertain.** The best match is {best_crop} at {best_p:.1%}, below the threshold of {threshold:.1%}. "
            "Treat this as no recommendation and ask an expert."
        )
    for crop, p in ranked:
        st.write(f"{crop}: {p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
    if not is_proba:
        st.caption("This model has no calibrated probabilities: the percentages are rescaled scores.")

    notes = advisor.row_warnings(meta, row.iloc[0])
    if notes:
        st.subheader("Input checks")
        for level, message in notes:
            (st.error if level == "outside" else st.warning)(message)
        st.caption("Values outside the training ranges are extrapolation: the output is unreliable there.")


def tab_batch(model, meta: dict, threshold: float) -> None:
    st.subheader("Batch prediction from a CSV file")
    st.write("Upload a CSV with these columns (extra columns are kept and ignored by the model):")
    st.code(", ".join(meta["features"]))
    template = advisor.template_dataframe(meta).to_csv(index=False).encode("utf-8")
    st.download_button("Download a CSV template", template, file_name="crop_template.csv", mime="text/csv")

    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is None:
        return
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:  # unreadable or empty file
        st.error(f"Could not read this file as CSV: {exc}")
        return
    missing = advisor.missing_columns(meta, df)
    if missing:
        st.error("Missing column(s): " + ", ".join(missing))
        return
    if df.empty:
        st.error("The file has no rows.")
        return

    result = advisor.predict_table(model, meta, df, threshold)
    out = pd.concat([df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(out))
    c2.metric("Answered", f"{(out['decision'] == 'answered').mean():.1%}")
    c3.metric("Rows with range warnings", int((out["range_warnings"] != "").sum()))
    st.dataframe(out)
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="crop_predictions.csv", mime="text/csv")
    st.caption(f"Rows below the confidence threshold ({threshold:.1%}) are marked 'UNCERTAIN'.")


def tab_about(meta: dict) -> None:
    st.subheader("About the model")
    st.write(
        f"**Model:** {meta.get('model_name')} ({meta.get('model_class')}) · **Task:** {meta.get('task')} · "
        f"**Training rows:** {meta.get('n_train')} · **Test rows:** {meta.get('n_test')} · **Seed:** {meta.get('random_state')}"
    )
    st.write("**Crops the model knows:** " + ", ".join(meta["classes"]))

    results = meta.get("test_results", {})
    ci = results.get("bootstrap_ci95", {})
    if ci:
        st.markdown("**Test-set results (held out, evaluated once, bootstrap 95% confidence intervals)**")
        table = pd.DataFrame(ci).T.rename(columns={"estimate": "estimate", "low": "CI low", "high": "CI high"})
        st.dataframe(table.round(5))
    cv = results.get("cv_reference")
    if cv:
        st.caption(
            f"Tuned cross-validation macro-F1 was {cv.get('tuned_cv_f1_mean', float('nan')):.4f} "
            f"(fold std {cv.get('tuned_cv_f1_std', float('nan')):.4f}); it is slightly optimistic because the settings were chosen on those folds."
        )
    thr = results.get("confidence_threshold_on_test")
    if thr:
        st.markdown("**Confidence threshold, applied once to the test set**")
        st.dataframe(pd.DataFrame(thr, index=["test"]).T)

    if advisor.REPORT_PATH.exists():
        report = json.loads(advisor.REPORT_PATH.read_text(encoding="utf-8"))
        per_class = pd.DataFrame({k: v for k, v in report.items() if k in meta["classes"]}).T
        if not per_class.empty:
            st.markdown("**Per-crop results on the test set**")
            st.dataframe(per_class[["precision", "recall", "f1-score", "support"]].round(4))

    with st.expander("Hyperparameters"):
        st.json(meta.get("hyperparameters", {}))
    with st.expander("Training ranges used for the input checks"):
        st.dataframe(pd.DataFrame(meta["training_ranges"]).T.round(3))

    st.markdown(
        "**How to read the confidence threshold.** The model gives a probability for each crop. If the highest one is below "
        "the threshold, the app answers 'uncertain' instead of recommending a crop. A higher threshold means fewer wrong "
        "answers but more cases sent to an expert. The default comes from out-of-fold training predictions for a chosen precision target."
    )
    st.markdown(
        "**Limitations.** The training data look simulated (clipped values, crop-specific generators), so the scores describe "
        "how well crop profiles can be recovered, not performance on real farms. Soil type and budget are strong shortcuts in "
        "this dataset. Only 14 crops are covered. Inputs outside the training ranges are unreliable."
    )


def main() -> None:
    model, meta = load_or_stop()
    st.title("🌱 Exotic Crop Advisor")
    show_warning_banner(meta)

    with st.sidebar:
        st.header("Decision threshold")
        threshold = st.slider(
            "Minimum confidence to give a recommendation", 0.0, 1.0, advisor.default_threshold(meta), 0.005,
            help="Below this top probability the app answers 'uncertain'.",
        )
        st.caption(f"Default: {advisor.default_threshold(meta):.3f} (chosen for a precision target of {meta.get('precision_target', 'n/a')}).")
        st.divider()
        st.caption("Educational prototype. Never rely on it alone for real planting or investment decisions.")

    t_single, t_batch, t_about = st.tabs(["Single prediction", "Batch CSV", "About the model"])
    with t_single:
        tab_single(model, meta, threshold)
    with t_batch:
        tab_batch(model, meta, threshold)
    with t_about:
        tab_about(meta)


if __name__ == "__main__":
    main()
