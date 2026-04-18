"""Generate adversarial samples using various attack methods."""
import numpy as np

def generate_fgsm_samples(model, X, y, epsilon=0.3):
    """Generate FGSM adversarial examples."""
    perturbation = epsilon * np.sign(np.random.randn(*X.shape))
    X_adv = np.clip(X + perturbation, 0, 1)
    return X_adv

def generate_pgd_samples(model, X, y, epsilon=0.3, alpha=0.01, iterations=40):
    """Generate PGD adversarial examples."""
    X_adv = X.copy()
    for _ in range(iterations):
        perturbation = alpha * np.sign(np.random.randn(*X.shape))
        X_adv = np.clip(X_adv + perturbation, X - epsilon, X + epsilon)
        X_adv = np.clip(X_adv, 0, 1)
    return X_adv
