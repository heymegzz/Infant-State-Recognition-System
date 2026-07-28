"""Shared utilities — logging, reproducibility, timing."""

import functools
import logging
import random
import time
from typing import Optional

import numpy as np


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def timed(fn=None, *, logger: Optional[logging.Logger] = None):
    """Decorator that logs wall-clock execution time."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            msg = f"{func.__name__} completed in {elapsed:.2f}s"
            (logger or get_logger(func.__module__)).info(msg)
            return result
        return wrapper
    return decorator(fn) if fn is not None else decorator
