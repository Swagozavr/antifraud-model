"""
Step 1 — Load input file.

Reads ./input/test.csv, validates required columns, saves to ./tmp/raw_data.pkl.
"""

import os
import pickle
import sys

import pandas as pd

INPUT_PATH = os.path.join("input", "test.csv")
OUTPUT_PATH = os.path.join("tmp", "raw_data.pkl")

REQUIRED_COLUMNS = [
    "transaction_time", "merch", "cat_id", "amount",
    "name_1", "name_2", "gender", "street", "one_city",
    "us_state", "post_code", "lat", "lon", "population_city",
    "jobs", "merchant_lat", "merchant_lon",
]


def load_data(input_path: str = INPUT_PATH) -> pd.DataFrame:
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Place test.csv in the ./input/ directory."
        )

    print(f"[load_data] Reading {input_path} ...")
    df = pd.read_csv(input_path)
    print(f"[load_data] Shape: {df.shape}")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[load_data] Missing required columns: {missing}")

    print(f"[load_data] Validation passed.")
    return df


def main():
    os.makedirs("tmp", exist_ok=True)
    df = load_data()
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(df, f)
    print(f"[load_data] Saved raw data → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
