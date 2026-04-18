"""Tests for data preprocessing pipeline."""
import numpy as np
import pytest

def test_data_loader():
    from src.data_preprocessing.data_loader import DataLoader
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_digits()
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert X_train.shape[1] == 64

def test_data_cleaner():
    from src.data_preprocessing.clean_data import DataCleaner
    cleaner = DataCleaner()
    X = np.array([[1, 2, np.nan], [4, 5, 6]])
    X_clean, _ = cleaner.clean(X, X.copy())
    assert not np.any(np.isnan(X_clean))
