"""Logic of the Streamlit app (no Streamlit import, so it can be unit-tested).

The app needs two files produced by the notebook (section 15) in the ``model`` folder:
``final_model.joblib`` and ``model_metadata.json``. ``car_utils.py`` must be importable,
because the saved pipeline contains the ``InvalidValueCleaner`` class.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

import car_utils  # noqa: F401  (needed to unpickle the pipeline)

SCIENTIFIC_WARNING = (
    "Educational estimate of an ASKING price, computed from a snapshot of UK used-car listings. "
    "It is not a valuation, an appraisal or financial advice. It can be wrong for cars that differ "
    "from the training data (rare models, unusual mileage or year, other countries, other periods) "
    "and it cannot see condition, options, service history or accidents. "
    "The range shown is an empirical interval of past errors, not a guarantee."
)

# coverage level -> (lower quantile key, upper quantile key) in reference_quantiles.json
COVERAGE = {"50%": ("q25", "q75"), "80%": ("q10", "q90"), "90%": ("q05", "q95")}


class ArtifactsMissing(Exception):
    pass


def load_artifacts(model_dir="model"):
    model_path = os.path.join(model_dir, "final_model.joblib")
    meta_path = os.path.join(model_dir, "model_metadata.json")
    missing = [p for p in (model_path, meta_path) if not os.path.exists(p)]
    if missing:
        raise ArtifactsMissing(
            "Missing file(s): " + ", ".join(missing) + ". Copy final_model.joblib and model_metadata.json "
            "from the notebook's outputs/ folder into the model/ folder.")
    model = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    quantiles = {}
    q_path = os.path.join(model_dir, "reference_quantiles.json")
    if os.path.exists(q_path):
        with open(q_path, encoding="utf-8") as f:
            quantiles = json.load(f)
    elif "relative_error_interval" in meta:                 # fallback: only the 80% range is known
        quantiles = {"q10": meta["relative_error_interval"]["q10"], "q90": meta["relative_error_interval"]["q90"]}
    return model, meta, quantiles


def available_coverages(quantiles):
    return [c for c, (lo, hi) in COVERAGE.items() if lo in quantiles and hi in quantiles]


def feature_columns(meta):
    return meta["numeric_features"] + meta["categorical_features"]


def row_warnings(row, meta):
    """Return the list of warnings for one input row (a dict or Series)."""
    notes = []
    for c in meta["numeric_features"]:
        v = pd.to_numeric(pd.Series([row.get(c)]), errors="coerce").iloc[0]
        if pd.isna(v):
            notes.append(f"{c} is missing or not a number")
            continue
        r = meta["numeric_ranges"][c]
        if v < r["min"] or v > r["max"]:
            notes.append(f"{c} = {v:g} is outside the training range [{r['min']:g}, {r['max']:g}]")
        elif v < r["p01"] or v > r["p99"]:
            notes.append(f"{c} = {v:g} is unusual (outside the 1st to 99th percentile [{r['p01']:g}, {r['p99']:g}])")
    plausible = meta.get("plausible_ranges", {})
    if "year" in plausible and not pd.isna(pd.to_numeric(pd.Series([row.get("year")]), errors="coerce").iloc[0]):
        lo, hi = plausible["year"]
        if not lo <= float(row["year"]) <= hi:
            notes.append(f"year is outside {lo} to {hi}: the model treats it as missing")
    if "mpg" in plausible and not pd.isna(pd.to_numeric(pd.Series([row.get("mpg")]), errors="coerce").iloc[0]):
        lo, hi = plausible["mpg"]
        if not lo <= float(row["mpg"]) <= hi:
            notes.append(f"mpg is outside {lo} to {hi}: the model treats it as missing")
    if str(row.get("fuelType")) != "Electric" and pd.to_numeric(pd.Series([row.get("engineSize")]), errors="coerce").iloc[0] == 0:
        notes.append("engineSize = 0 on a non-electric car: the model treats it as missing")
    for c in meta["categorical_features"]:
        v = row.get(c)
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            notes.append(f"{c} is missing")
        elif v not in meta["categorical_levels"][c]:
            notes.append(f"{c} = '{v}' was not seen in training (the model falls back on an average encoding)")
    brand, model_name = row.get("brand"), row.get("model")
    if brand in meta["brand_models"] and model_name in meta["categorical_levels"]["model"] \
            and model_name not in meta["brand_models"][brand]:
        notes.append(f"model '{model_name}' is not a known model of brand '{brand}'")
    return notes


def can_predict(row, meta):
    """A row needs all categorical values and numeric values that can be parsed (NaN numbers are imputed by the pipeline)."""
    for c in meta["categorical_features"]:
        v = row.get(c)
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            return False
    return True


def prepare_frame(df, meta):
    cols = feature_columns(meta)
    out = df[cols].copy()
    for c in meta["numeric_features"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in meta["categorical_features"]:
        out[c] = out[c].astype("object").where(out[c].notna(), None)
        out[c] = out[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return out


def predict_frame(model, df, meta, quantiles, coverage="80%"):
    """Predict a DataFrame; returns the input with estimate, range and warnings columns."""
    data = prepare_frame(df, meta)
    result = data.copy()
    ok = data.apply(lambda r: can_predict(r.to_dict(), meta), axis=1)
    est = pd.Series(np.nan, index=data.index, dtype=float)
    if ok.any():
        est.loc[ok] = model.predict(data.loc[ok])
    lo_key, hi_key = COVERAGE[coverage]
    result["estimate_GBP"] = est.round(0)
    result[f"range_low_{coverage}"] = (est * (1 + quantiles[lo_key])).round(0)
    result[f"range_high_{coverage}"] = (est * (1 + quantiles[hi_key])).round(0)
    result["warnings"] = data.apply(lambda r: "; ".join(row_warnings(r.to_dict(), meta)), axis=1)
    result.loc[~ok, "estimate_GBP"] = np.nan
    return result


def price_check(listed_price, estimate, tolerance_pct):
    """Compare a listed price with the estimate using an adjustable tolerance (percent)."""
    diff_pct = round(100 * (listed_price / estimate - 1), 6)      # rounding avoids float noise exactly at the threshold
    if diff_pct > tolerance_pct:
        verdict = "above"
    elif diff_pct < -tolerance_pct:
        verdict = "below"
    else:
        verdict = "within"
    return verdict, diff_pct
