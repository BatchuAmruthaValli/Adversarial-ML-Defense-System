"""General helper functions."""
import numpy as np
import time

def timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[TIMER] {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper

def set_seed(seed=42):
    np.random.seed(seed)
