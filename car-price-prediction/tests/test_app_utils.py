"""Unit tests of the app logic with a small synthetic model (no real data, no Streamlit needed).

Run with:  python -m pytest tests  (or: python tests/test_app_utils.py)
"""
import json
import os
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app_utils as au  # noqa: E402
from car_utils import InvalidValueCleaner  # noqa: E402

NUM = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT = ["model", "transmission", "fuelType", "brand"]


def _toy_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "model": rng.choice(["Fiesta", "Focus", "Golf", "Polo"], n),
        "year": rng.integers(2010, 2021, n).astype(float),
        "transmission": rng.choice(["Manual", "Automatic"], n),
        "mileage": rng.integers(1000, 90000, n).astype(float),
        "fuelType": rng.choice(["Petrol", "Diesel"], n),
        "tax": rng.choice([0.0, 125.0, 145.0], n),
        "mpg": rng.uniform(30, 70, n),
        "engineSize": rng.choice([1.0, 1.5, 2.0], n),
    })
    df["brand"] = np.where(df["model"].isin(["Fiesta", "Focus"]), "ford", "volkswagen")
    price = 3000 + 900 * (df["year"] - 2010) - 0.05 * df["mileage"] + 2500 * df["engineSize"]
    return df, price.clip(lower=500)


def _toy_model(df, y):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    pipe = Pipeline([("cleaner", InvalidValueCleaner()), ("prep", prep),
                     ("model", HistGradientBoostingRegressor(max_iter=50, random_state=0))])
    model = TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    return model.fit(df[NUM + CAT], y)


def _meta(df):
    return {
        "model_name": "toy", "model_family": "toy", "numeric_features": NUM, "categorical_features": CAT,
        "numeric_ranges": {c: {"min": float(df[c].min()), "max": float(df[c].max()), "p01": float(df[c].quantile(.01)),
                               "p99": float(df[c].quantile(.99)), "median": float(df[c].median())} for c in NUM},
        "plausible_ranges": {"year": [1990, 2025], "mpg": [5, 250]},
        "categorical_levels": {c: sorted(df[c].unique().tolist()) for c in CAT},
        "brand_models": {b: sorted(g["model"].unique().tolist()) for b, g in df.groupby("brand")},
        "relative_error_interval": {"q10": -0.1, "q90": 0.11},
        "test_metrics": {"MAE": 1.0, "RMSE": 1.0, "R2": 1.0, "MedAPE_pct": 1.0},
        "test_metrics_ci": {k: [0.9, 1.1] for k in ["MAE", "RMSE", "R2", "MedAPE_pct"]},
        "train_rows": len(df), "test_rows": 10,
    }


QUANT = {"q05": -0.13, "q10": -0.1, "q25": -0.05, "q50": 0.0, "q75": 0.05, "q90": 0.11, "q95": 0.15}


def test_predict_and_ranges():
    df, y = _toy_data(); model = _toy_model(df, y); meta = _meta(df)
    out = au.predict_frame(model, df.head(20), meta, QUANT, "80%")
    assert out["estimate_GBP"].notna().all()
    assert (out["range_low_80%"] < out["estimate_GBP"]).all() and (out["range_high_80%"] > out["estimate_GBP"]).all()
    wide = au.predict_frame(model, df.head(5), meta, QUANT, "90%")
    assert ((wide["range_high_90%"] - wide["range_low_90%"]) > (out.head(5)["range_high_80%"] - out.head(5)["range_low_80%"])).all()


def test_warnings_and_missing_rows():
    df, y = _toy_data(); model = _toy_model(df, y); meta = _meta(df)
    bad = df.head(4).copy()
    bad.loc[bad.index[0], "year"] = 2060
    bad.loc[bad.index[1], "model"] = "Unknown"
    bad.loc[bad.index[2], "brand"] = None
    bad.loc[bad.index[3], "mileage"] = 10 ** 7
    out = au.predict_frame(model, bad, meta, QUANT)
    assert "outside" in out.iloc[0]["warnings"]
    assert "not seen in training" in out.iloc[1]["warnings"]
    assert np.isnan(out.iloc[2]["estimate_GBP"]) and "brand is missing" in out.iloc[2]["warnings"]
    assert "training range" in out.iloc[3]["warnings"]
    assert out.iloc[[0, 1, 3]]["estimate_GBP"].notna().all()


def test_brand_model_mismatch_and_text_numbers():
    df, y = _toy_data(); model = _toy_model(df, y); meta = _meta(df)
    row = df.head(1).copy(); row["brand"] = "volkswagen"; row["model"] = "Fiesta"; row["year"] = "2015"
    out = au.predict_frame(model, row, meta, QUANT)
    assert "not a known model" in out.iloc[0]["warnings"] and out.iloc[0]["estimate_GBP"] > 0


def test_price_check():
    assert au.price_check(11000, 10000, 10)[0] == "within"
    assert au.price_check(12000, 10000, 10)[0] == "above"
    assert au.price_check(8000, 10000, 10)[0] == "below"


def test_load_artifacts_roundtrip_and_missing():
    df, y = _toy_data(); model = _toy_model(df, y); meta = _meta(df)
    with tempfile.TemporaryDirectory() as d:
        try:
            au.load_artifacts(d); raise AssertionError("expected ArtifactsMissing")
        except au.ArtifactsMissing:
            pass
        joblib.dump(model, os.path.join(d, "final_model.joblib"))
        with open(os.path.join(d, "model_metadata.json"), "w") as f:
            json.dump(meta, f)
        m2, meta2, q = au.load_artifacts(d)           # no reference_quantiles.json: falls back on the metadata interval
        assert au.available_coverages(q) == ["80%"]
        assert np.allclose(m2.predict(df.head(5)[NUM + CAT]), model.predict(df.head(5)[NUM + CAT]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
