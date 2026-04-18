"""Feature engineering for improved model robustness."""
import numpy as np

class FeatureEngineer:
    def transform(self, X_train, X_test):
        X_train = self._add_gradient_features(X_train)
        X_test = self._add_gradient_features(X_test)
        return X_train, X_test

    def _add_gradient_features(self, X):
        if X.ndim == 2 and X.shape[1] == 64:
            imgs = X.reshape(-1, 8, 8)
            grad_x = np.diff(imgs, axis=2, prepend=imgs[:, :, :1])
            grad_y = np.diff(imgs, axis=1, prepend=imgs[:, :1, :])
            grad_mag = np.sqrt(grad_x**2 + grad_y**2).reshape(-1, 64)
            return np.hstack([X, grad_mag])
        return X
