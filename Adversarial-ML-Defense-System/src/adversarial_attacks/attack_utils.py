"""Attack utility functions."""
import numpy as np

def compute_perturbation_norm(X_clean, X_adv, norm="l2"):
    diff = X_adv - X_clean
    if norm == "l2":
        return np.sqrt(np.sum(diff**2, axis=1)).mean()
    elif norm == "linf":
        return np.max(np.abs(diff), axis=1).mean()

def success_rate(model, X_adv, y_true):
    preds = model.predict(X_adv)
    return np.mean(preds != y_true)
