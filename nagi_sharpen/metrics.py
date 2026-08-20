from __future__ import annotations

import math

import numpy as np


def mse(prediction: np.ndarray, target: np.ndarray) -> float:
    diff = prediction.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    value = mse(prediction, target)
    if value <= 0.0:
        return float("inf")
    return 20.0 * math.log10(float(data_range)) - 10.0 * math.log10(value)
