"""Logging utilities."""
import logging
import os
from config import LOG_LEVEL, LOG_FILE

def setup_logger(name="aml_defense"):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    fh = logging.FileHandler(LOG_FILE)
    ch = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger
