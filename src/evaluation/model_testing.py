"""Model testing and validation."""
import numpy as np

class ModelTester:
    def __init__(self, model):
        self.model = model

    def test_accuracy(self, X, y):
        return self.model.evaluate(X, y)

    def test_robustness(self, X_clean, X_adv, y):
        acc_clean = self.model.evaluate(X_clean, y)
        acc_adv = self.model.evaluate(X_adv, y)
        return {"clean_accuracy": acc_clean, "adversarial_accuracy": acc_adv,
                "robustness_ratio": acc_adv / acc_clean if acc_clean > 0 else 0}
