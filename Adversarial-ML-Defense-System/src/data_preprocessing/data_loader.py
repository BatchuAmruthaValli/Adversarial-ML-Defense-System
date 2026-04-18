"""Data loading utilities."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np

class DataLoader:
    def load_digits(self):
        digits = load_digits()
        X = digits.data / 16.0  # Normalize to [0, 1]
        y = digits.target
        return train_test_split(X, y, test_size=0.2, random_state=42)
