"""
Run once locally to train XGBoost on the full train.csv and save model artifacts.

Usage:
    python train_save_model.py --train train.csv
"""

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

SEED = 42
N_FOLDS = 5
MODELS_DIR = "models"

CAT_COLS = ["merch_clean", "cat_id", "gender", "us_state", "one_city", "jobs", "customer_key"]
DROP_COLS = ["transaction_time", "merch", "name_1", "name_2", "street", "post_code", "target"]


# ---------------------------------------------------------------------------
# Feature engineering (single source of truth — imported by preprocess.py)
# ---------------------------------------------------------------------------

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


def compute_aggregations(train: pd.DataFrame) -> dict:
    merch_stats = train.groupby("merch_clean").agg(
        merch_fraud_rate=("target", "mean"),
        merch_tx_count=("target", "count"),
        merch_avg_amount=("amount", "mean"),
        merch_std_amount=("amount", "std"),
        merch_med_amount=("amount", "median"),
    ).reset_index()

    cat_stats = train.groupby("cat_id").agg(
        cat_fraud_rate=("target", "mean"),
        cat_avg_amount=("amount", "mean"),
        cat_std_amount=("amount", "std"),
    ).reset_index()

    state_stats = train.groupby("us_state").agg(
        state_fraud_rate=("target", "mean"),
        state_avg_amount=("amount", "mean"),
    ).reset_index()

    job_stats = train.groupby("jobs").agg(
        job_fraud_rate=("target", "mean"),
        job_avg_amount=("amount", "mean"),
    ).reset_index()

    cust_stats = train.groupby("customer_key").agg(
        cust_tx_count=("target", "count"),
        cust_fraud_rate=("target", "mean"),
        cust_avg_amount=("amount", "mean"),
        cust_max_amount=("amount", "max"),
        cust_std_amount=("amount", "std"),
        cust_unique_merch=("merch_clean", "nunique"),
        cust_unique_cat=("cat_id", "nunique"),
    ).reset_index()

    hour_stats = train.groupby("hour").agg(
        hour_fraud_rate=("target", "mean"),
    ).reset_index()

    return {
        "merch_stats": merch_stats,
        "cat_stats": cat_stats,
        "state_stats": state_stats,
        "job_stats": job_stats,
        "cust_stats": cust_stats,
        "hour_stats": hour_stats,
    }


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
        df[col] = ser.apply(lambda x: le.transform([x])[0] if x in known else -1)
    return df


def full_pipeline(df: pd.DataFrame, aggs: dict, encoders: dict, feat_cols: list) -> np.ndarray:
    df = base_features(df)
    df = merge_aggregations(df, aggs)
    df = relative_features(df)
    df = encode_categoricals(df, encoders)
    return df[feat_cols].astype(float).values


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv", help="Path to train.csv")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"Loading {args.train} ...")
    train = pd.read_csv(args.train)
    print(f"  Shape: {train.shape}")

    # Base features
    train = base_features(train)

    # Aggregations (fit on train)
    print("Computing aggregations ...")
    aggs = compute_aggregations(train)

    # Merge aggs
    train = merge_aggregations(train, aggs)
    train = relative_features(train)

    # Label encoders (fit on train)
    print("Fitting label encoders ...")
    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col].astype(str).fillna("__na__"))
        encoders[col] = le

    # Feature columns
    feat_cols = [c for c in train.columns if c not in DROP_COLS]

    X = train[feat_cols].astype(float).values
    y = train["target"].values

    neg, pos = (y == 0).sum(), (y == 1).sum()
    spw = neg / pos
    print(f"  neg={neg}  pos={pos}  scale_pos_weight={spw:.1f}")

    # CV to find optimal threshold
    print(f"Running {N_FOLDS}-fold CV to find threshold ...")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(X))

    cv_params = dict(
        objective="binary:logistic",
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=30,
        reg_alpha=0.05,
        reg_lambda=0.1,
        scale_pos_weight=spw,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
        eval_metric="logloss",
        early_stopping_rounds=150,
    )

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        m = xgb.XGBClassifier(**cv_params)
        m.fit(
            X[tr_idx], y[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            verbose=False,
        )
        oof_probs[val_idx] = m.predict_proba(X[val_idx])[:, 1]
        f1 = f1_score(y[val_idx], (oof_probs[val_idx] >= 0.5).astype(int))
        print(f"  Fold {fold} | best_iter={m.best_iteration} | F1@0.5={f1:.4f}")

    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        f = f1_score(y, (oof_probs >= t).astype(int))
        if f > best_f1:
            best_f1, best_thresh = f, t
    print(f"  OOF F1={best_f1:.4f}  threshold={best_thresh:.2f}")

    # Retrain on full data (no early stopping, use mean best_iter from CV)
    print("Training final model on full data ...")
    final_params = dict(
        objective="binary:logistic",
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=30,
        reg_alpha=0.05,
        reg_lambda=0.1,
        scale_pos_weight=spw,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X, y)

    # Feature importances (gain)
    raw_importance = final_model.get_booster().get_score(importance_type="gain")
    # Map f0, f1, ... -> actual feature names
    feat_importance = {feat_cols[int(k[1:])]: float(v) for k, v in raw_importance.items()}
    top5 = dict(sorted(feat_importance.items(), key=lambda x: x[1], reverse=True)[:5])

    # Save artifacts
    model_path = os.path.join(MODELS_DIR, "model.json")
    final_model.save_model(model_path)
    print(f"  Model saved → {model_path}")

    aggs_path = os.path.join(MODELS_DIR, "aggregations.pkl")
    with open(aggs_path, "wb") as f:
        pickle.dump(aggs, f)
    print(f"  Aggregations saved → {aggs_path}")

    enc_path = os.path.join(MODELS_DIR, "label_encoders.pkl")
    with open(enc_path, "wb") as f:
        pickle.dump(encoders, f)
    print(f"  Label encoders saved → {enc_path}")

    meta = {
        "threshold": float(best_thresh),
        "oof_f1": float(best_f1),
        "feature_cols": feat_cols,
        "feature_importances": feat_importance,
        "top5_feature_importances": top5,
        "scale_pos_weight": float(spw),
    }
    meta_path = os.path.join(MODELS_DIR, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Metadata saved → {meta_path}")

    print("\nDone. All artifacts in ./models/")
    print(f"Top-5 features by gain: {top5}")


if __name__ == "__main__":
    main()
