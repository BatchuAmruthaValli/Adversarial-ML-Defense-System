"""Process raw datasets into training-ready format."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from config import PROCESSED_DIR
import os

def process_digits(df):
    X = df.drop("target", axis=1).values
    y = df["target"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    pd.DataFrame(X_train).to_csv(os.path.join(PROCESSED_DIR, "cleaned_digits.csv"), index=False)
    return X_train, X_test, y_train, y_test
