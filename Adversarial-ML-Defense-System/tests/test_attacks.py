"""Tests for adversarial attack implementations."""
import numpy as np

def test_fgsm_attack():
    from src.adversarial_attacks.fgsm_attack import FGSMAttack
    from src.models.cnn_model import CNNModel
    model = CNNModel()
    X = np.random.rand(50, 64)
    y = np.random.randint(0, 10, 50)
    model.train(X, y, epochs=5)
    attack = FGSMAttack(epsilon=0.3)
    X_adv = attack.generate(model, X, y)
    assert X_adv.shape == X.shape
    assert np.all(X_adv >= 0) and np.all(X_adv <= 1)

def test_pgd_attack():
    from src.adversarial_attacks.pgd_attack import PGDAttack
    from src.models.cnn_model import CNNModel
    model = CNNModel()
    X = np.random.rand(20, 64)
    y = np.random.randint(0, 10, 20)
    model.train(X, y, epochs=3)
    attack = PGDAttack(epsilon=0.3, alpha=0.01, iterations=5)
    X_adv = attack.generate(model, X, y)
    assert X_adv.shape == X.shape
