"""Global configuration for the Adversarial ML Defense System."""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ADVERSARIAL_DIR = os.path.join(DATA_DIR, "adversarial_samples")
EXPERIMENTS_DIR = os.path.join(BASE_DIR, "experiments")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# Model parameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 50
NUM_CLASSES = 10

# Attack parameters
FGSM_EPSILON = 0.3
PGD_EPSILON = 0.3
PGD_ALPHA = 0.01
PGD_ITERATIONS = 40
DEEPFOOL_MAX_ITER = 50

# Defense parameters
ADVERSARIAL_TRAINING_RATIO = 0.5
DISTILLATION_TEMPERATURE = 20.0
FEATURE_SQUEEZING_BIT_DEPTH = 5
ANOMALY_DETECTION_THRESHOLD = 0.95

# Detection
CONFIDENCE_THRESHOLD = 0.7
INPUT_VALIDATION_BOUNDS = (-1.0, 1.0)

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = os.path.join(BASE_DIR, "system.log")
