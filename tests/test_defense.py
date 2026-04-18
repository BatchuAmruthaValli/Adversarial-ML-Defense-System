"""Tests for defense mechanisms."""
import numpy as np

def test_feature_squeezing():
    from src.defense_mechanisms.feature_squeezing import FeatureSqueezer
    squeezer = FeatureSqueezer(bit_depth=5)
    X = np.random.rand(10, 64)
    X_squeezed = squeezer.squeeze(X)
    assert X_squeezed.shape == X.shape
    assert np.all(X_squeezed >= 0) and np.all(X_squeezed <= 1)

def test_anomaly_detector():
    from src.defense_mechanisms.anomaly_detection import AnomalyDetector
    detector = AnomalyDetector(threshold=0.95)
    X_clean = np.random.rand(100, 64)
    detector.fit(X_clean)
    X_test = np.random.rand(10, 64) * 100  # Anomalous
    detections = detector.detect(X_test)
    assert len(detections) == 10
