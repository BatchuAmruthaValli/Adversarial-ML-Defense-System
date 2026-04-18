"""Projected Gradient Descent (PGD) attack implementation."""
import numpy as np

class PGDAttack:
    def __init__(self, epsilon=0.3, alpha=0.01, iterations=40):
        self.epsilon = epsilon
        self.alpha = alpha
        self.iterations = iterations

    def generate(self, model, X, y):
        X_adv = X.copy()
        for i in range(self.iterations):
            gradients = model.get_gradients(X_adv, y)
            X_adv = X_adv + self.alpha * np.sign(gradients)
            perturbation = np.clip(X_adv - X, -self.epsilon, self.epsilon)
            X_adv = np.clip(X + perturbation, 0, 1)
        return X_adv
