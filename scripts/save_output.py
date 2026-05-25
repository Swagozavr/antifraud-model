"""
Step 4 — Save output files.

Reads ./tmp/scores.pkl and writes to ./output/:
  - submission.csv          (index, prediction)
  - feature_importance.json (top-5 features by gain)
  - scores_distribution.png (KDE of predicted probabilities)
"""

import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")  # headless — no display needed inside Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCORES_PATH = os.path.join("tmp", "scores.pkl")
OUTPUT_DIR = "output"


def save_submission(predictions: np.ndarray) -> str:
    path = os.path.join(OUTPUT_DIR, "submission.csv")
    df = pd.DataFrame({"index": range(len(predictions)), "prediction": predictions})
    df.to_csv(path, index=False)
    print(f"[save_output] submission.csv → {path}  (rows={len(df)})")
    return path


def save_feature_importance(top5: dict) -> str:
    path = os.path.join(OUTPUT_DIR, "feature_importance.json")
    with open(path, "w") as f:
        json.dump(top5, f, indent=2)
    print(f"[save_output] feature_importance.json → {path}")
    return path


def save_score_distribution(probabilities: np.ndarray) -> str:
    path = os.path.join(OUTPUT_DIR, "scores_distribution.png")

    fig, ax = plt.subplots(figsize=(9, 5))

    # Histogram with density
    ax.hist(probabilities, bins=80, density=True, alpha=0.55,
            color="#4C8BE2", edgecolor="white", linewidth=0.4, label="All samples")

    # Separate distributions for class 0 / class 1 predictions
    # (using the stored threshold to split)
    ax.axvline(x=0.5, color="gray", linestyle=":", linewidth=1, label="Threshold 0.5")

    # KDE via numpy histogram smoothed with gaussian
    from scipy.stats import gaussian_kde  # optional but nice
    try:
        kde = gaussian_kde(probabilities, bw_method=0.15)
        xs = np.linspace(0, 1, 300)
        ax.plot(xs, kde(xs), color="#E25A4C", linewidth=2, label="KDE")
    except Exception:
        pass  # skip KDE if scipy not available

    ax.set_xlabel("Predicted Fraud Probability", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Distribution of Model Scores", fontsize=14, fontweight="bold")
    ax.legend()
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"[save_output] scores_distribution.png → {path}")
    return path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[save_output] Loading scores ...")
    with open(SCORES_PATH, "rb") as f:
        result = pickle.load(f)

    save_submission(result["predictions"])
    save_feature_importance(result["top5_feature_importances"])
    save_score_distribution(result["probabilities"])

    print("[save_output] All output files written successfully.")


if __name__ == "__main__":
    main()
