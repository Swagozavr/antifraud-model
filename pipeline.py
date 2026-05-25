"""
Orchestrator — runs the 4-step scoring pipeline in sequence.

Steps:
  1. load_data.py    — read input/test.csv → tmp/raw_data.pkl
  2. preprocess.py   — feature engineering → tmp/processed_data.pkl
  3. score.py        — model inference → tmp/scores.pkl
  4. save_output.py  — write output/ files
"""

import subprocess
import sys
import os
import shutil

STEPS = [
    ("scripts/load_data.py",   "Load data"),
    ("scripts/preprocess.py",  "Preprocess"),
    ("scripts/score.py",       "Score"),
    ("scripts/save_output.py", "Save output"),
]


def run_step(script: str, description: str):
    print(f"\n{'='*55}")
    print(f"  {description}")
    print(f"{'='*55}")
    result = subprocess.run(
        [sys.executable, script],
        check=False,
    )
    if result.returncode != 0:
        print(f"\n[pipeline] ERROR: step '{description}' failed (exit code {result.returncode}).")
        sys.exit(result.returncode)


def main():
    # Ensure tmp dir exists and is clean
    os.makedirs("tmp", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    print("\nFraud Scoring Pipeline")
    print(f"Python: {sys.executable}")

    for script, description in STEPS:
        run_step(script, description)

    print("\n" + "="*55)
    print("  Pipeline completed successfully.")
    print("  Results are in ./output/")
    print("="*55 + "\n")

    # Clean up tmp after success
    shutil.rmtree("tmp", ignore_errors=True)


if __name__ == "__main__":
    main()
