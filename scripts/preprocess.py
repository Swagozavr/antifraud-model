"""
Step 2 — Preprocess data.

Loads ./tmp/raw_data.pkl, applies the same feature engineering used during training
(using pre-computed aggregations and label encoders from ./models/),
saves result to ./tmp/processed_data.pkl.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

RAW_PATH = os.path.join("tmp", "raw_data.pkl")
OUT_PATH = os.path.join("tmp", "processed_data.pkl")
MODELS_DIR = "models"


def haversine_np(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df["transaction_time"])
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["dist_km"] = haversine_np(
        df["lat"].values, df["lon"].values,
        df["merchant_lat"].values, df["merchant_lon"].values,
    )
    df["log_dist"] = np.log1p(df["dist_km"])
    df["log_amount"] = np.log1p(df["amount"])
    df["pop_log"] = np.log1p(df["population_city"])
    df["merch_clean"] = df["merch"].str.replace(r"^fraud_", "", regex=True)
    df["customer_key"] = df["name_1"].astype(str) + "_" + df["name_2"].astype(str)
    return df


def merge_aggregations(df: pd.DataFrame, aggs: dict) -> pd.DataFrame:
    df = df.merge(aggs["merch_stats"], on="merch_clean", how="left")
    df = df.merge(aggs["cat_stats"], on="cat_id", how="left")
    df = df.merge(aggs["state_stats"], on="us_state", how="left")
    df = df.merge(aggs["job_stats"], on="jobs", how="left")
    df = df.merge(aggs["cust_stats"], on="customer_key", how="left")
    df = df.merge(aggs["hour_stats"], on="hour", how="left")
    return df


def relative_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-6
    df["amount_vs_merch"] = df["amount"] / (df["merch_avg_amount"] + eps)
    df["amount_vs_cat"] = df["amount"] / (df["cat_avg_amount"] + eps)
    df["amount_vs_cust"] = df["amount"] / (df["cust_avg_amount"] + eps)
    df["amount_vs_state"] = df["amount"] / (df["state_avg_amount"] + eps)
    df["amount_z_merch"] = (df["amount"] - df["merch_avg_amount"]) / (df["merch_std_amount"] + eps)
    df["amount_z_cat"] = (df["amount"] - df["cat_avg_amount"]) / (df["cat_std_amount"] + eps)
    df["amount_z_cust"] = (df["amount"] - df["cust_avg_amount"]) / (df["cust_std_amount"] + eps)
    df["amount_is_max_cust"] = (df["amount"] >= df["cust_max_amount"] * 0.95).astype(int)
    df["merch_fraud_x_dist"] = df["merch_fraud_rate"] * df["dist_km"]
    df["cust_fraud_x_amount"] = df["cust_fraud_rate"] * df["log_amount"]
    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = df.copy()
    for col, le in encoders.items():
        known = set(le.classes_)
        ser = df[col].astype(str).fillna("__na__")
        df[col] = ser.apply(lambda x: int(le.transform([x])[0]) if x in known else -1)
    return df


def preprocess(raw_df: pd.DataFrame, aggs: dict, encoders: dict, feat_cols: list) -> dict:
    df = base_features(raw_df)
    df = merge_aggregations(df, aggs)
    df = relative_features(df)
    df = encode_categoricals(df, encoders)

    # Fill any NaNs from unseen categories in aggregations
    X = df[feat_cols].astype(float).fillna(0).values
    return {"X": X, "feature_cols": feat_cols}


def main():
    os.makedirs("tmp", exist_ok=True)

    print("[preprocess] Loading raw data ...")
    with open(RAW_PATH, "rb") as f:
        raw_df = pickle.load(f)

    print("[preprocess] Loading model artifacts ...")
    with open(os.path.join(MODELS_DIR, "aggregations.pkl"), "rb") as f:
        aggs = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoders.pkl"), "rb") as f:
        encoders = pickle.load(f)

    import json
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    feat_cols = meta["feature_cols"]

    result = preprocess(raw_df, aggs, encoders, feat_cols)
    print(f"[preprocess] Feature matrix shape: {result['X'].shape}")

    with open(OUT_PATH, "wb") as f:
        pickle.dump(result, f)
    print(f"[preprocess] Saved → {OUT_PATH}")


if __name__ == "__main__":
    main()
