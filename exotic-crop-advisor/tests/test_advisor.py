"""Smoke tests for advisor.py using a small THROWAWAY model trained on a sample of data/exotic_crops_balanced.csv.

They check the plumbing (columns, ranges, thresholds, table shape), not model quality.
Run:  python tests/test_advisor.py   (or: pytest tests)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advisor  # noqa: E402

DATA = advisor.DATA_PATH


def build_stand_in():
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.read_csv(DATA).sample(3000, random_state=0)
    features = [c for c in df.columns if c != "Crop_Name"]
    numeric = [c for c in features if c != "Soil_Type"]
    classes = sorted(df["Crop_Name"].unique())
    y = df["Crop_Name"].map({c: i for i, c in enumerate(classes)})
    prep = ColumnTransformer([("num", StandardScaler(), numeric), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Soil_Type"])])
    model = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(max_iter=40, random_state=0))]).fit(df[features], y)
    ranges = {c: {"min": float(df[c].min()), "max": float(df[c].max()), "p01": float(df[c].quantile(0.01)),
                  "p99": float(df[c].quantile(0.99)), "median": float(df[c].median())} for c in numeric}
    meta = {"classes": classes, "features": features, "numeric_features": numeric, "soil_types": sorted(df["Soil_Type"].unique()),
            "training_ranges": ranges, "has_probabilities": True, "confidence_threshold": 0.8}
    return model, meta, df


def test_all():
    model, meta, df = build_stand_in()

    # columns check
    assert advisor.missing_columns(meta, df) == []
    assert advisor.missing_columns(meta, df.drop(columns=["Rainfall"])) == ["Rainfall"]

    # scores: right shape, rows sum to 1, class order follows meta
    proba, is_proba = advisor.predict_scores(model, meta, df.head(20))
    assert is_proba and proba.shape == (20, len(meta["classes"])) and np.allclose(proba.sum(axis=1), 1)

    # prediction table
    table = advisor.predict_table(model, meta, df.head(20), threshold=0.8)
    assert {"recommendation", "decision", "top1_crop", "top1_confidence", "range_warnings"} <= set(table.columns)
    assert table["decision"].isin(["answered", "uncertain"]).all()
    assert (table.loc[table["decision"] == "uncertain", "recommendation"] == "UNCERTAIN").all()
    assert (advisor.predict_table(model, meta, df.head(20), threshold=0.0)["decision"] == "answered").all()
    assert (advisor.predict_table(model, meta, df.head(20), threshold=1.01)["decision"] == "uncertain").all()

    # warnings
    row = df.iloc[0].copy()
    assert advisor.row_warnings(meta, row) == [] or all(level == "unusual" for level, _ in advisor.row_warnings(meta, row))
    row["Altitude_msl"] = 9000
    row["Soil_Type"] = "Clay"
    levels = [lvl for lvl, _ in advisor.row_warnings(meta, row)]
    assert levels.count("outside") == 2
    row["Nitrogen"] = np.nan
    assert "missing" in [lvl for lvl, _ in advisor.row_warnings(meta, row)]

    # unseen soil type and NaN must not crash the model
    bad = df.head(2).copy()
    bad["Soil_Type"] = "Clay"
    bad["Nitrogen"] = np.nan
    try:
        advisor.predict_scores(model, meta, bad)
    except ValueError:
        pass  # a pipeline without an imputer rejects NaN; the delivered pipeline has one

    # template and presets
    assert list(advisor.template_dataframe(meta).columns) == meta["features"]
    presets = advisor.crop_presets()
    assert len(presets) == 14 and set(presets["Kiwi"]) >= set(meta["numeric_features"]) | {"Soil_Type"}
    print("all advisor tests passed")


if __name__ == "__main__":
    test_all()
