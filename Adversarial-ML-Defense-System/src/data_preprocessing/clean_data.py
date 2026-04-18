"""Data cleaning and preprocessing utilities."""
import numpy as np

class DataCleaner:
    def clean(self, X_train, X_test):
        X_train = self._remove_nan(X_train)
        X_test = self._remove_nan(X_test)
        X_train = self._normalize(X_train)
        X_test = self._normalize(X_test)
        return X_train, X_test

    def _remove_nan(self, X):
        return np.nan_to_num(X, nan=0.0)

    def _normalize(self, X):
        X_min, X_max = X.min(), X.max()
        if X_max - X_min > 0:
            return (X - X_min) / (X_max - X_min)
        return X
