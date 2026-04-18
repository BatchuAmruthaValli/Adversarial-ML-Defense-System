"""Fast Gradient Sign Method (FGSM) attack implementation."""
import numpy as np

class FGSMAttack:
    def __init__(self, epsilon=0.3):
        self.epsilon = epsilon

    def generate(self, model, X, y):
        gradients = model.get_gradients(X, y)
        perturbation = self.epsilon * np.sign(gradients)
        X_adv = np.clip(X + perturbation, 0, 1)
        return X_adv
