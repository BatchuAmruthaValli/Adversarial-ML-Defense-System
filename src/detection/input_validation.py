"""Input validation and sanitization."""
import numpy as np

class InputValidator:
    def __init__(self, bounds=(-1.0, 1.0)):
        self.lower, self.upper = bounds

    def validate(self, X):
        in_bounds = np.all((X >= self.lower) & (X <= self.upper), axis=1)
        no_nan = ~np.any(np.isnan(X), axis=1)
        return in_bounds & no_nan

    def sanitize(self, X):
        X = np.nan_to_num(X, nan=0.0)
        return np.clip(X, self.lower, self.upper)
