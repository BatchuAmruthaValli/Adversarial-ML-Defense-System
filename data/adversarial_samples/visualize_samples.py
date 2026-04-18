"""Visualize adversarial samples vs clean samples."""
import matplotlib.pyplot as plt
import numpy as np

def plot_comparison(X_clean, X_adv, y, n_samples=5):
    fig, axes = plt.subplots(2, n_samples, figsize=(15, 6))
    for i in range(n_samples):
        axes[0, i].imshow(X_clean[i].reshape(8, 8), cmap="gray")
        axes[0, i].set_title(f"Clean: {y[i]}")
        axes[0, i].axis("off")
        axes[1, i].imshow(X_adv[i].reshape(8, 8), cmap="gray")
        axes[1, i].set_title("Adversarial")
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig("adversarial_comparison.png", dpi=150)
    print("[OK] Saved adversarial_comparison.png")
