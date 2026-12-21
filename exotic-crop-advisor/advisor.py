"""Prediction helpers for the Exotic Crop Advisor (no Streamlit dependency, so they can be tested alone)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "exotic_crop_model.joblib"
META_PATH = ROOT / "model" / "model_metadata.json"
REPORT_PATH = ROOT / "results" / "classification_report.json"
DATA_PATH = ROOT / "data" / "exotic_crops_balanced.csv"

FALLBACK_WARNING = (
    "Educational decision-support prototype, not agronomic, financial or investment advice. "
    "Trained on a dataset that looks synthetic and never validated on real farms. "
    "Do not choose a crop for real land from this output alone."
)


def load_artifacts(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH):
    """Load the exported pipeline and its metadata. Raises FileNotFoundError with a clear message."""
    import joblib

    model_path, meta_path = Path(model_path), Path(meta_path)
    missing = [str(p) for p in (model_path, meta_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing file(s): " + ", ".join(missing) + ". Run the notebook (sections 15 to 16) "
            "and copy the generated 'model/' folder next to app.py."
        )
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, meta


def missing_columns(meta: dict, df: pd.DataFrame) -> list[str]:
    return [c for c in meta["features"] if c not in df.columns]


def row_warnings(meta: dict, row: pd.Series) -> list[tuple[str, str]]:
    """Return (level, message) pairs. Levels: 'outside' (beyond training min/max), 'unusual' (beyond the 1st-99th percentile), 'missing'."""
    notes: list[tuple[str, str]] = []
    for col, rng in meta["training_ranges"].items():
        v = pd.to_numeric(row.get(col), errors="coerce")
        if pd.isna(v):
            notes.append(("missing", f"{col} is missing or not a number (it will be replaced by the training median)"))
        elif v < rng["min"] or v > rng["max"]:
            notes.append(("outside", f"{col} = {v:g} is outside the training range [{rng['min']:.4g}, {rng['max']:.4g}]"))
        elif v < rng["p01"] or v > rng["p99"]:
            notes.append(("unusual", f"{col} = {v:g} is unusual (beyond the 1st-99th percentile [{rng['p01']:.4g}, {rng['p99']:.4g}])"))
    soil = row.get("Soil_Type")
    if soil not in meta["soil_types"]:
        notes.append(("outside", f"Soil_Type '{soil}' was never seen in training"))
    return notes


def predict_scores(model, meta: dict, df: pd.DataFrame) -> tuple[np.ndarray, bool]:
    """Class scores in the order of meta['classes']. Second value: True if they are real probabilities."""
    X = df[meta["features"]].copy()
    for col in meta["numeric_features"]:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if hasattr(model, "predict_proba"):
        scores, is_proba = model.predict_proba(X), True
    else:
        raw = model.decision_function(X)
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        scores, is_proba = e / e.sum(axis=1, keepdims=True), False
    class_ids = np.asarray(getattr(model, "classes_", np.arange(scores.shape[1])))
    out = np.zeros((scores.shape[0], len(meta["classes"])))
    out[:, class_ids.astype(int)] = scores
    return out, is_proba


def top_k(meta: dict, proba_row: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    order = np.argsort(proba_row)[::-1][:k]
    return [(meta["classes"][i], float(proba_row[i])) for i in order]


def default_threshold(meta: dict) -> float:
    t = meta.get("confidence_threshold")
    return float(t) if t is not None else 0.0


def predict_table(model, meta: dict, df: pd.DataFrame, threshold: float, k: int = 3) -> pd.DataFrame:
    """One row per input row: ranked crops, confidence, decision and range warnings."""
    proba, _ = predict_scores(model, meta, df)
    rows = []
    for i in range(len(df)):
        ranked = top_k(meta, proba[i], k)
        answered = ranked[0][1] >= threshold
        rec = {"recommendation": ranked[0][0] if answered else "UNCERTAIN", "decision": "answered" if answered else "uncertain"}
        for j, (crop, p) in enumerate(ranked, start=1):
            rec[f"top{j}_crop"], rec[f"top{j}_confidence"] = crop, round(p, 4)
        notes = row_warnings(meta, df.iloc[i])
        rec["range_warnings"] = "; ".join(m for _, m in notes)
        rows.append(rec)
    return pd.DataFrame(rows, index=df.index)


def template_dataframe(meta: dict) -> pd.DataFrame:
    row = {c: round(meta["training_ranges"][c]["median"], 2) for c in meta["numeric_features"]}
    row["Soil_Type"] = meta["soil_types"][0]
    return pd.DataFrame([row])[meta["features"]]


def crop_presets(data_path: Path = DATA_PATH) -> dict[str, dict]:
    """Typical profile (median numbers, most common soil) of each crop, from the training file if it is available."""
    data_path = Path(data_path)
    if not data_path.exists():
        return {}
    df = pd.read_csv(data_path)
    num = df.select_dtypes("number").columns
    out = {}
    for crop, g in df.groupby("Crop_Name"):
        profile = g[num].median().round(2).to_dict()
        profile["Soil_Type"] = g["Soil_Type"].mode().iloc[0]
        out[crop] = profile
    return out
