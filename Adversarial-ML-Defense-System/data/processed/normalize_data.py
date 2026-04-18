"""Normalize data for model input."""
import numpy as np

def normalize(X, method="minmax"):
    if method == "minmax":
        X_min, X_max = X.min(axis=0), X.max(axis=0)
        denom = X_max - X_min
        denom[denom == 0] = 1
        return (X - X_min) / denom
    elif method == "zscore":
        mean, std = X.mean(axis=0), X.std(axis=0)
        std[std == 0] = 1
        return (X - mean) / std
