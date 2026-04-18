"""Tests for ML models."""
import numpy as np

def test_cnn_model():
    from src.models.cnn_model import CNNModel
    model = CNNModel(num_classes=10)
    X = np.random.rand(100, 64)
    y = np.random.randint(0, 10, 100)
    history = model.train(X, y, epochs=5)
    assert len(history["accuracy"]) == 5
    preds = model.predict(X)
    assert len(preds) == 100
