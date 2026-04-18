"""Monitor model prediction confidence for anomalies."""
import numpy as np

class ConfidenceMonitor:
    def __init__(self, threshold=0.7):
        self.threshold = threshold
        self.history = []

    def check(self, confidence_scores):
        low_confidence = confidence_scores < self.threshold
        self.history.extend(confidence_scores.tolist())
        return low_confidence

    def get_alert_rate(self):
        if not self.history:
            return 0.0
        return np.mean(np.array(self.history) < self.threshold)
