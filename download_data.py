"""Step 1: download the Kaggle dataset.

Dataset: Heart Failure Prediction (fedesoriano/heart-failure-prediction)

Setup (one time):
    pip install kagglehub
    # Create an API token at https://www.kaggle.com/settings -> "Create New Token"
    # and set KAGGLE_USERNAME / KAGGLE_KEY, or place kaggle.json in ~/.kaggle/

Run:
    python download_data.py
"""
import shutil
from pathlib import Path

import kagglehub

DATASET = "fedesoriano/heart-failure-prediction"
TARGET_DIR = Path(__file__).parent / "data"


def main():
    dest = TARGET_DIR / "heart.csv"
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Dataset already available at {dest}")
        return

    cache_path = Path(kagglehub.dataset_download(DATASET))
    TARGET_DIR.mkdir(exist_ok=True)
    csv_files = list(cache_path.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"No CSV found in {cache_path}")
    shutil.copy(csv_files[0], dest)
    print(f"Dataset saved to {dest}")


if __name__ == "__main__":
    main()
