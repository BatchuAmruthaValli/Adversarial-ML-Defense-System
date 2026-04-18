"""Adversarial training defense mechanism."""
import numpy as np

class AdversarialTrainer:
    def __init__(self, ratio=0.5):
        self.ratio = ratio

    def train(self, model, X, y):
        n_adv = int(len(X) * self.ratio)
        gradients = model.get_gradients(X[:n_adv], y[:n_adv])
        X_adv = np.clip(X[:n_adv] + 0.3 * np.sign(gradients), 0, 1)
        X_combined = np.vstack([X, X_adv])
        y_combined = np.concatenate([y, y[:n_adv]])
        model.train(X_combined, y_combined, epochs=10)
        return model
