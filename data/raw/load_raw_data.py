"""Load raw data from CSV files."""
import pandas as pd
import os
from config import RAW_DIR

def load_raw_digits():
    path = os.path.join(RAW_DIR, "digits_raw.csv")
    if not os.path.exists(path):
        from data.raw.download_dataset import download_digits
        download_digits()
    return pd.read_csv(path)
