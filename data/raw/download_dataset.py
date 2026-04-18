"""Download raw datasets for training and evaluation."""
import os
from sklearn.datasets import load_digits
import pandas as pd
from config import RAW_DIR

def download_digits():
    """Download the digits dataset and save as CSV."""
    print("[INFO] Downloading digits dataset...")
    digits = load_digits()
    df = pd.DataFrame(digits.data)
    df["target"] = digits.target
    os.makedirs(RAW_DIR, exist_ok=True)
    df.to_csv(os.path.join(RAW_DIR, "digits_raw.csv"), index=False)
    print(f"[OK] Saved {len(df)} samples to digits_raw.csv")

if __name__ == "__main__":
    download_digits()
