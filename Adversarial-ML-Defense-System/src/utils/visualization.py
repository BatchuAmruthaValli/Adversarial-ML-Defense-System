"""Visualization utilities for attacks and defenses."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot_attack_comparison(results, save_path="attack_comparison.png"):
    names = list(results.keys())
    accuracies = [r["accuracy_drop"] for r in results.values()]
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, accuracies, color=["#00BCD4", "#FF5722", "#4CAF50"])
    plt.title("Attack Effectiveness Comparison")
    plt.ylabel("Model Accuracy Under Attack")
    plt.ylim(0, 1)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_defense_results(defenses, save_path="defense_results.png"):
    names = list(defenses.keys())
    accs = [d.get("accuracy", d.get("detection_rate", 0)) for d in defenses.values()]
    plt.figure(figsize=(10, 6))
    plt.barh(names, accs, color="#00BCD4")
    plt.title("Defense Mechanism Performance")
    plt.xlabel("Accuracy / Detection Rate")
    plt.xlim(0, 1)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
