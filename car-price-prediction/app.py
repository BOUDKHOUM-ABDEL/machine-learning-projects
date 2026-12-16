"""Streamlit app: used-car asking-price estimate (UK listings).

Run with:  streamlit run app.py
"""
import io
import os

import pandas as pd
import streamlit as st

import app_utils as au

st.set_page_config(page_title="Used car price estimate (UK)", page_icon="🚗", layout="wide")

# ------------------------------------------------------------------ artifacts
@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return au.load_artifacts("model")

try:
    model, meta, quantiles = get_artifacts()
except au.ArtifactsMissing as exc:
    st.title("Used car price estimate (UK)")
    st.error(str(exc))
    st.stop()

coverages = au.available_coverages(quantiles)
if not coverages:
    st.error("model/reference_quantiles.json is missing or incomplete, so no prediction range can be shown.")
    st.stop()

# ------------------------------------------------------------------ header and permanent warning
st.title("Used car price estimate (UK)")
st.warning("**Scientific warning.** " + au.SCIENTIFIC_WARNING)

with st.sidebar:
    st.header("Settings")
    coverage = st.select_slider(
        "Prediction range (share of past predictions that fell inside it)", options=coverages,
        value="80%" if "80%" in coverages else coverages[0])
    tolerance = st.slider(
        "Tolerance threshold for a listed price (%)", min_value=2, max_value=40, value=10, step=1,
        help="A listed price is flagged as 'above' or 'below' the estimate when it differs by more than this percentage.")
    st.caption("The range comes from the errors the model made on cars it had not seen during training (out-of-fold). "
               "A wider range covers more cases but is less precise.")

tab_single, tab_batch, tab_about = st.tabs(["Single prediction", "Batch (CSV)", "About the model"])

# ------------------------------------------------------------------ single prediction
with tab_single:
    levels = meta["categorical_levels"]
    ranges = meta["numeric_ranges"]
    col1, col2, col3 = st.columns(3)
    with col1:
        brand = st.selectbox("Brand", levels["brand"], index=0)
        models_for_brand = meta["brand_models"].get(brand, levels["model"])
        model_name = st.selectbox("Model", models_for_brand)
        fuel = st.selectbox("Fuel type", levels["fuelType"], index=levels["fuelType"].index("Petrol") if "Petrol" in levels["fuelType"] else 0)
        transmission = st.selectbox("Transmission", levels["transmission"],
                                    index=levels["transmission"].index("Manual") if "Manual" in levels["transmission"] else 0)
    with col2:
        year = st.number_input("Year", value=int(ranges["year"]["median"]), step=1, format="%d")
        mileage = st.number_input("Mileage", value=float(ranges["mileage"]["median"]), min_value=0.0, step=500.0)
        engine = st.number_input("Engine size (litres)", value=float(ranges["engineSize"]["median"]), min_value=0.0, step=0.1)
    with col3:
        tax = st.number_input("Road tax (GBP per year)", value=float(ranges["tax"]["median"]), min_value=0.0, step=5.0)
        mpg = st.number_input("Fuel economy (mpg)", value=float(ranges["mpg"]["median"]), min_value=0.0, step=0.5)
        listed = st.number_input("Optional: listed price (GBP) to check", value=0.0, min_value=0.0, step=100.0)

    if st.button("Estimate the price", type="primary"):
        row = pd.DataFrame([{"model": model_name, "year": year, "transmission": transmission, "mileage": mileage,
                             "fuelType": fuel, "tax": tax, "mpg": mpg, "engineSize": engine, "brand": brand}])
        out = au.predict_frame(model, row, meta, quantiles, coverage).iloc[0]
        estimate = out["estimate_GBP"]
        low, high = out[f"range_low_{coverage}"], out[f"range_high_{coverage}"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated asking price", f"£{estimate:,.0f}")
        c2.metric(f"Typical range ({coverage})", f"£{low:,.0f} to £{high:,.0f}")
        c3.metric("Range width", f"±{100 * (high - low) / (2 * estimate):.0f}%")
        if listed > 0:
            verdict, diff = au.price_check(listed, estimate, tolerance)
            msg = f"The listed price (£{listed:,.0f}) is {diff:+.1f}% compared with the estimate; tolerance is ±{tolerance}%."
            if verdict == "within":
                st.success("Within tolerance. " + msg)
            else:
                st.info(f"{'Above' if verdict == 'above' else 'Below'} tolerance. " + msg)
        if out["warnings"]:
            for note in out["warnings"].split("; "):
                st.warning(note)
        st.caption("Errors in pounds grow with the price: very expensive and rare cars were under-predicted on average.")

# ------------------------------------------------------------------ batch prediction
with tab_batch:
    cols = au.feature_columns(meta)
    st.write("Upload a CSV file with these columns (names are not case-sensitive): " + ", ".join(f"`{c}`" for c in cols) + ".")
    template = pd.DataFrame([{"model": "Fiesta", "year": 2017, "transmission": "Manual", "mileage": 30000, "fuelType": "Petrol",
                              "tax": 145, "mpg": 55.4, "engineSize": 1.0, "brand": "ford"}])[cols]
    st.download_button("Download a CSV template", template.to_csv(index=False).encode("utf-8"), "template.csv", "text/csv")
    upload = st.file_uploader("CSV file", type=["csv"])
    MAX_ROWS = 50000
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
        except Exception as exc:
            st.error(f"The file could not be read: {exc}")
            raw = None
        if raw is not None:
            lower = {c.lower(): c for c in raw.columns}
            wanted = {c: lower.get(c.lower()) for c in cols}
            absent = [c for c, found in wanted.items() if found is None]
            if absent:
                st.error("Missing columns: " + ", ".join(absent))
            elif len(raw) == 0:
                st.error("The file has no rows.")
            elif len(raw) > MAX_ROWS:
                st.error(f"The file has {len(raw):,} rows; the limit is {MAX_ROWS:,}.")
            else:
                data = raw.rename(columns={found: c for c, found in wanted.items()})
                result = au.predict_frame(model, data, meta, quantiles, coverage)
                n_bad = int(result["estimate_GBP"].isna().sum())
                n_warn = int((result["warnings"] != "").sum())
                st.write(f"{len(result):,} rows, {len(result) - n_bad:,} predicted, {n_bad:,} could not be predicted (missing categorical values), "
                         f"{n_warn:,} with warnings.")
                st.dataframe(result.head(200))
                st.download_button("Download the predictions (CSV)", result.to_csv(index=False).encode("utf-8"),
                                   "predictions.csv", "text/csv")

# ------------------------------------------------------------------ about
with tab_about:
    st.subheader("About the model")
    st.write(f"**Model:** {meta['model_name']} (family: {meta['model_family']}), trained on a log-price target and converted back to GBP. "
             f"Trained on {meta['train_rows']:,} listings; evaluated once on {meta['test_rows']:,} held-out listings.")
    tm, ci = meta["test_metrics"], meta["test_metrics_ci"]
    metrics = pd.DataFrame({
        "Test value": [tm["MAE"], tm["RMSE"], tm["R2"], tm["MedAPE_pct"]],
        "95% interval low": [ci["MAE"][0], ci["RMSE"][0], ci["R2"][0], ci["MedAPE_pct"][0]],
        "95% interval high": [ci["MAE"][1], ci["RMSE"][1], ci["R2"][1], ci["MedAPE_pct"][1]],
    }, index=["MAE (GBP)", "RMSE (GBP)", "R2", "Median % error"])
    st.dataframe(metrics.round(3))
    st.write("**How to read this:** the MAE is the average miss in pounds; the median % error is the typical relative miss. "
             "The interval covers sampling variability on the test set only, not a change of market or period.")
    st.write("**Prediction range:** quantiles of (actual / predicted) - 1 measured on out-of-fold predictions: " +
             ", ".join(f"{k} = {v:+.3f}" for k, v in quantiles.items() if k.startswith("q")))
    st.write("**Inputs the model was trained on**")
    rng = pd.DataFrame(meta["numeric_ranges"]).T[["min", "p01", "median", "p99", "max"]]
    st.dataframe(rng)
    st.write("**Known limitations**")
    st.markdown("- Asking prices from one UK snapshot, not transaction prices.\n"
                "- No information on condition, options, colour, location or service history.\n"
                "- Absolute errors grow with the price; the most expensive cars are under-predicted on average.\n"
                "- A few training listings are probably data-entry errors.\n"
                "- Warnings are shown when an input is outside the range seen in training.")
    st.caption(f"Library versions at export: {meta.get('versions', {})}")
    for fig, title in [("figures/14_02_permutation_importance.png", "Permutation importance"),
                       ("figures/13_02_test_residuals.png", "Residuals on the test set")]:
        if os.path.exists(fig):
            st.image(fig, caption=title)
