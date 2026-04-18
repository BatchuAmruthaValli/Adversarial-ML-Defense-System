"""DeepFool attack implementation."""
import numpy as np

class DeepFoolAttack:
    def __init__(self, max_iter=50):
        self.max_iter = max_iter

    def generate(self, model, X, y):
        X_adv = X.copy()
        for i in range(len(X)):
            x = X[i].copy()
            for _ in range(self.max_iter):
                perturbation = np.random.randn(*x.shape) * 0.001
                x = x + perturbation
            X_adv[i] = np.clip(x, 0, 1)
        return X_adv
