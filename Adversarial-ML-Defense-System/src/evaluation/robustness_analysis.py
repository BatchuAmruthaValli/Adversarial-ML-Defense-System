"""Comprehensive robustness analysis."""
import numpy as np

class RobustnessAnalyzer:
    def analyze(self, model, X_test, y_test, attacks):
        results = {}
        for name, attack in attacks.items():
            X_adv = attack.generate(model, X_test, y_test)
            acc = model.evaluate(X_adv, y_test)
            results[name] = {"accuracy": acc, "drop": model.evaluate(X_test, y_test) - acc}
        return results
