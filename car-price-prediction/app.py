"""Streamlit app: used-car asking-price estimate (UK listings).

Run with:  streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

import app_utils as au

st.set_page_config(page_title="AutoWorth | UK Car Valuation", page_icon="🚘", layout="wide", initial_sidebar_state="expanded")

# Visual layer only. Model inputs, calculations and scientific caveats remain unchanged.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');
:root {--navy:#0c1830;--teal:#00c8ae;--muted:#64748b;--line:#e4eaf1;}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {font-family:'DM Sans',sans-serif;}
[data-testid="stAppViewContainer"] {background:linear-gradient(145deg,#f3f7fc 0%,#ffffff 55%,#f2f8f8 100%);color:#0c1830;}
[data-testid="block-container"] {max-width:1250px;padding-top:1.6rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Outfit',sans-serif !important;letter-spacing:-.6px;}
[data-testid="stSidebar"] {background:#101e35;border-right:1px solid #283c57;}
[data-testid="stSidebar"] * {color:#eaf2ff;}
[data-testid="stSidebar"] [data-testid="stSlider"] *,[data-testid="stSidebar"] [data-testid="stSelectSlider"] * {color:#eaf2ff;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-weight:600;}
[data-testid="stSidebar"] [data-baseweb="slider"] {padding-top:.8rem;}
.brand-mark {display:flex;align-items:center;gap:12px;margin:3px 0 20px;font-weight:800;font-size:23px;letter-spacing:-.8px;}
.brand-icon {background:linear-gradient(135deg,#00c8ae,#36a5e8);border-radius:13px;padding:10px;font-size:22px;}
.sidebar-kicker {text-transform:uppercase;letter-spacing:2px;color:#7ff4d8;font-size:11px;font-weight:800;margin:22px 0 10px;}
.hero {position:relative;overflow:hidden;background:radial-gradient(circle at 81% 30%,#275477 0%,transparent 34%),linear-gradient(115deg,#101c36,#162946 65%,#0c484a);border-radius:24px;padding:42px 46px;margin:8px 0 20px;color:white;box-shadow:0 20px 44px rgba(12,24,48,.15);}
.hero::after {content:'🚘';position:absolute;right:7%;top:3%;font-size:145px;opacity:.17;transform:rotate(-12deg);pointer-events:none;}
.hero-label {color:#83f5da;font-size:12px;letter-spacing:2.1px;text-transform:uppercase;font-weight:800;margin-bottom:15px;}
.hero-title {color:#fff;font:800 clamp(30px,4vw,51px)/1.08 'Outfit',sans-serif;letter-spacing:-1.7px;margin:0 0 14px;max-width:690px;}
.hero-sub {font-size:15px;line-height:1.8;color:#c4d2e3;max-width:580px;margin:0;}
.hero-pills {display:flex;gap:9px;flex-wrap:wrap;margin-top:24px;}
.hero-pills span {border:1px solid rgba(255,255,255,.23);background:rgba(255,255,255,.07);padding:7px 13px;border-radius:24px;font-size:12px;font-weight:700;}
.section-heading {margin:26px 0 14px;}
.section-heading h2 {font-size:25px;margin:0;color:#14223b;}
.section-heading p {margin:5px 0 2px;color:#65758e;font-size:14px;}
div[data-testid="stVerticalBlockBorderWrapper"] > div {border-color:var(--line);border-radius:18px;background:rgba(255,255,255,.9);box-shadow:0 7px 22px rgba(27,49,83,.035);}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:8px;background:#e9eff7;border-radius:14px;padding:6px;margin:8px 0 15px;}
div[data-testid="stTabs"] button[role="tab"] {border-radius:10px;padding:11px 20px;font-weight:700;color:#52627b;}
div[data-testid="stTabs"] button[aria-selected="true"] {background:white;color:#0b7d7e;box-shadow:0 3px 10px rgba(14,36,60,.08);}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {display:none;}
div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input,div[data-testid="stSelectbox"]>div>div {border-radius:10px;}
div.stButton >button[kind="primary"] {background:linear-gradient(110deg,#00a998,#058db5);color:#fff;border:0;border-radius:12px;padding:15px 27px;font-weight:800;box-shadow:0 8px 20px rgba(0,151,151,.2);}
div.stButton >button[kind="primary"]:hover {background:linear-gradient(110deg,#008c83,#026c93);color:white;}
div[data-testid="stMetric"] {background:linear-gradient(145deg,#f5fafc,white);padding:20px;border:1px solid #dfebef;border-radius:15px;min-height:128px;}
div[data-testid="stMetricLabel"] {font-weight:700;color:#526581;}
div[data-testid="stMetricValue"] {font:700 clamp(18px,2vw,28px) 'Outfit',sans-serif;color:#0b777c;}
[data-testid="stFileUploader"] {border-radius:14px;}
[data-testid="stAlert"] {border-radius:13px;}
.footer-note {text-align:center;padding-top:35px;font-size:12px;color:#8190a5;}
@media(max-width:700px){.hero{padding:29px 24px}.hero::after{font-size:90px;right:-7%;top:18%}.hero-title{max-width:100%}.hero-sub{max-width:100%}[data-testid="block-container"]{padding-left:1rem;padding-right:1rem;}div[data-testid="stTabs"] button[role="tab"]{padding:8px 10px;font-size:12px;}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ artifacts
@st.cache_resource(show_spinner="Loading the model...")
def get_artifacts():
    return au.load_artifacts("model")

try:
    model, meta, quantiles = get_artifacts()
except au.ArtifactsMissing as exc:
    st.title("AutoWorth | UK Car Valuation")
    st.error(str(exc))
    st.stop()

coverages = au.available_coverages(quantiles)
if not coverages:
    st.error("model/reference_quantiles.json is missing or incomplete, so no prediction range can be shown.")
    st.stop()

# ------------------------------------------------------------------ header and permanent warning
st.markdown("""
<div class="hero">
  <div class="hero-label">AUTOWORTH &nbsp; / &nbsp; SMART CAR VALUATION</div>
  <h1 class="hero-title">Find the value behind<br>every vehicle.</h1>
  <p class="hero-sub">Explore data-driven used-car asking-price estimates for UK listings. Compare a seller's price, get a prediction range, or value cars in bulk.</p>
  <div class="hero-pills"><span>✦ AI-assisted estimate</span><span>◈ UK used cars</span><span>✓ Price comparison</span></div>
</div>
""", unsafe_allow_html=True)
st.warning("**Scientific warning.** " + au.SCIENTIFIC_WARNING)

with st.sidebar:
    st.markdown('<div class="brand-mark"><span class="brand-icon">🚘</span>AutoWorth</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-kicker">Valuation controls</div>', unsafe_allow_html=True)
    st.header("Fine-tune your estimate")
    coverage = st.select_slider(
        "Prediction range (share of past predictions that fell inside it)", options=coverages,
        value="80%" if "80%" in coverages else coverages[0])
    tolerance = st.slider(
        "Tolerance threshold for a listed price (%)", min_value=2, max_value=40, value=10, step=1,
        help="A listed price is flagged as 'above' or 'below' the estimate when it differs by more than this percentage.")
    st.caption("The range comes from the errors the model made on cars it had not seen during training (out-of-fold). "
               "A wider range covers more cases but is less precise.")

tab_single, tab_batch, tab_about = st.tabs(["🚗  Car valuation", "📁  Batch predictions", "📊  Model insights"])

# ------------------------------------------------------------------ single prediction
with tab_single:
    st.markdown('<div class="section-heading"><h2>Tell us about the car</h2><p>Enter the vehicle details to calculate an estimated asking price.</p></div>', unsafe_allow_html=True)
    levels = meta["categorical_levels"]
    ranges = meta["numeric_ranges"]
    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        st.markdown("#### 🚙 Vehicle details")
        brand = st.selectbox("Brand", levels["brand"], index=0)
        models_for_brand = meta["brand_models"].get(brand, levels["model"])
        model_name = st.selectbox("Model", models_for_brand)
        fuel = st.selectbox("Fuel type", levels["fuelType"], index=levels["fuelType"].index("Petrol") if "Petrol" in levels["fuelType"] else 0)
        transmission = st.selectbox("Transmission", levels["transmission"],
                                    index=levels["transmission"].index("Manual") if "Manual" in levels["transmission"] else 0)
    with col2:
        st.markdown("#### 🛣️ Specifications")
        year = st.number_input("Year", value=int(ranges["year"]["median"]), step=1, format="%d")
        mileage = st.number_input("Mileage", value=float(ranges["mileage"]["median"]), min_value=0.0, step=500.0)
        engine = st.number_input("Engine size (litres)", value=float(ranges["engineSize"]["median"]), min_value=0.0, step=0.1)
    with col3:
        st.markdown("#### 💷 Running costs & price")
        tax = st.number_input("Road tax (GBP per year)", value=float(ranges["tax"]["median"]), min_value=0.0, step=5.0)
        mpg = st.number_input("Fuel economy (mpg)", value=float(ranges["mpg"]["median"]), min_value=0.0, step=0.5)
        listed = st.number_input("Optional: listed price (GBP) to check", value=0.0, min_value=0.0, step=100.0)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("✦ Estimate my car's value", type="primary", use_container_width=True):
        row = pd.DataFrame([{"model": model_name, "year": year, "transmission": transmission, "mileage": mileage,
                             "fuelType": fuel, "tax": tax, "mpg": mpg, "engineSize": engine, "brand": brand}])
        out = au.predict_frame(model, row, meta, quantiles, coverage).iloc[0]
        estimate = out["estimate_GBP"]
        low, high = out[f"range_low_{coverage}"], out[f"range_high_{coverage}"]
        st.markdown('<div class="section-heading"><h2>Your valuation result</h2><p>Indicative pricing based on the model and your selected prediction coverage.</p></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="medium")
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
    st.markdown('<div class="section-heading"><h2>Value multiple cars at once</h2><p>Upload a CSV file and export a complete set of predictions.</p></div>', unsafe_allow_html=True)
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
    st.markdown('<div class="section-heading"><h2>Understand the model</h2><p>See how estimates are evaluated, interpreted and limited.</p></div>', unsafe_allow_html=True)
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

st.markdown('<div class="footer-note">AUTOWORTH · Research-based estimates, not guaranteed transaction values.</div>', unsafe_allow_html=True)
