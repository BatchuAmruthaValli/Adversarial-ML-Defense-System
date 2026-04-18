# Adversarial ML Defense System

A comprehensive system for detecting, defending against, and evaluating adversarial attacks on machine learning models.

## Features
- **Multiple Attack Implementations**: FGSM, PGD, DeepFool
- **Defense Mechanisms**: Adversarial Training, Defensive Distillation, Feature Squeezing, Anomaly Detection, Ensemble Defense
- **Real-time Detection**: Input validation, confidence monitoring
- **Evaluation**: Robustness analysis, comprehensive metrics

## Installation
```bash
pip install -r requirements.txt
```

## Quick Start
```bash
python main.py --mode train        # Train base model
python main.py --mode attack       # Run adversarial attacks
python main.py --mode defend       # Apply defense mechanisms
python main.py --mode evaluate     # Evaluate robustness
python main.py --mode pipeline     # Run full pipeline
```

## Project Structure
```
├── data/           # Raw, processed, and adversarial data
├── src/            # Source code (models, attacks, defenses)
├── experiments/    # Results and comparison reports
├── deployment/     # API and Docker deployment
├── reports/        # Project documentation
└── tests/          # Unit tests
```
