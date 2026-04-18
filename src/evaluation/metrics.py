"""Evaluation metrics for adversarial robustness."""
import numpy as np

def compute_robustness_score(clean_acc, adv_acc):
    return adv_acc / clean_acc if clean_acc > 0 else 0

def attack_success_rate(y_true, y_pred_adv):
    return np.mean(y_true != y_pred_adv)

def perturbation_magnitude(X_clean, X_adv, norm="l2"):
    diff = X_adv.flatten() - X_clean.flatten()
    if norm == "l2":
        return np.linalg.norm(diff)
    return np.max(np.abs(diff))
