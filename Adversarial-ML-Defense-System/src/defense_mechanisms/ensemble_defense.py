"""Ensemble defense combining multiple defense strategies."""
import numpy as np

class EnsembleDefense:
    def __init__(self):
        self.defenses = []

    def add_defense(self, defense):
        self.defenses.append(defense)

    def predict(self, models, X):
        predictions = [m.predict(X) for m in models]
        predictions = np.array(predictions)
        from scipy.stats import mode
        result, _ = mode(predictions, axis=0)
        return result.flatten()
