"""Anomaly detection for adversarial input identification."""
import numpy as np

class AnomalyDetector:
    def __init__(self, threshold=0.95):
        self.threshold = threshold
        self.mean = None
        self.std = None

    def fit(self, X_clean):
        self.mean = X_clean.mean(axis=0)
        self.std = X_clean.std(axis=0) + 1e-8

    def detect(self, X):
        if self.mean is None:
            return np.zeros(len(X), dtype=bool)
        z_scores = np.abs((X - self.mean) / self.std)
        max_z = z_scores.max(axis=1)
        return max_z > self.threshold * 10
