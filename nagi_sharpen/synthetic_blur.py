from __future__ import annotations

import math
import random

import numpy as np


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(3, int(length) | 1)
    kernel = np.zeros((length, length), dtype=np.float32)
    center = length // 2
    angle = math.radians(angle_deg)
    dx = math.cos(angle)
    dy = math.sin(angle)
    for index in range(length):
        offset = index - center
        x = int(round(center + dx * offset))
        y = int(round(center + dy * offset))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1.0
    kernel /= max(kernel.sum(), 1e-6)
    return kernel


def apply_random_blur(
    rgb: np.ndarray,
    *,
    motion_prob: float = 0.65,
    motion_min_length: int = 5,
    motion_max_length: int = 31,
    gaussian_min_sigma: float = 0.8,
    gaussian_max_sigma: float = 3.0,
    noise_prob: float = 0.35,
) -> np.ndarray:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("opencv-python is required for synthetic training blur") from exc

    image = rgb.astype(np.float32) / 255.0
    mode = random.random()
    if mode < motion_prob:
        min_len = max(3, int(motion_min_length) | 1)
        max_len = max(min_len + 2, int(motion_max_length) | 1)
        kernel = motion_kernel(random.randrange(min_len, max_len + 1, 2), random.uniform(0.0, 180.0))
        blurred = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    else:
        sigma = random.uniform(float(gaussian_min_sigma), float(gaussian_max_sigma))
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)

    if random.random() < noise_prob:
        noise = np.random.normal(0.0, random.uniform(0.001, 0.008), size=blurred.shape).astype(np.float32)
        blurred = blurred + noise

    return np.clip(blurred * 255.0, 0, 255).astype(np.uint8)
