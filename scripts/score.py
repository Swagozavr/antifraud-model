"""
Step 3 — Score processed data.

Loads ./tmp/processed_data.pkl and ./models/model.json,
generates predicted probabilities and binary labels,
saves results to ./tmp/scores.pkl.
"""

import json
import os
import pickle

import numpy as np
import xgboost as xgb

PROCESSED_PATH = os.path.join("tmp", "processed_data.pkl")
OUT_PATH = os.path.join("tmp", "scores.pkl")
MODELS_DIR = "models"


def score(X: np.ndarray, model: xgb.XGBClassifier, threshold: float) -> dict:
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return {
        "probabilities": probabilities,
        "predictions": predictions,
        "threshold": threshold,
    }


def main():
    os.makedirs("tmp", exist_ok=True)

    print("[score] Loading processed data ...")
    with open(PROCESSED_PATH, "rb") as f:
        data = pickle.load(f)
    X = data["X"]
    print(f"[score] Feature matrix: {X.shape}")

    print("[score] Loading model ...")
    model = xgb.XGBClassifier()
    model.load_model(os.path.join(MODELS_DIR, "model.json"))

    print("[score] Loading metadata ...")
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    threshold = meta["threshold"]
    feature_importances = meta["feature_importances"]
    top5 = meta["top5_feature_importances"]
    print(f"[score] Using threshold={threshold:.2f}")

    result = score(X, model, threshold)
    result["feature_importances"] = feature_importances
    result["top5_feature_importances"] = top5

    n_pos = result["predictions"].sum()
    n_total = len(result["predictions"])
    print(f"[score] Predicted fraud: {n_pos}/{n_total} ({100*n_pos/n_total:.2f}%)")

    with open(OUT_PATH, "wb") as f:
        pickle.dump(result, f)
    print(f"[score] Saved → {OUT_PATH}")


if __name__ == "__main__":
    main()
