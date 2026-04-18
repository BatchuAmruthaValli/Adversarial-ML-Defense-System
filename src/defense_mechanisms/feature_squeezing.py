"""Feature squeezing defense mechanism."""
import numpy as np

class FeatureSqueezer:
    def __init__(self, bit_depth=5):
        self.bit_depth = bit_depth

    def squeeze(self, X):
        max_val = 2**self.bit_depth - 1
        return np.round(X * max_val) / max_val

    def detect(self, model, X, threshold=0.05):
        X_squeezed = self.squeeze(X)
        pred_orig = model.predict(X)
        pred_squeezed = model.predict(X_squeezed)
        return pred_orig != pred_squeezed
