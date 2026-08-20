from __future__ import annotations

import numpy as np


def as_float32_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("expected an HWC RGB image")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr.astype(np.float32) / 255.0)
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr.astype(np.float32) / 65535.0)
    return np.ascontiguousarray(arr.astype(np.float32))


def to_uint8_display(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    return np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    image = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.where(image <= 0.0031308, image * 12.92, 1.055 * np.power(image, 1.0 / 2.4) - 0.055).astype(np.float32)


def decode_transfer(image: np.ndarray, transfer: str) -> np.ndarray:
    transfer = transfer.lower()
    if transfer in {"linear", "prophoto-linear"}:
        return np.ascontiguousarray(image.astype(np.float32))
    if transfer in {"srgb", "sRGB".lower()}:
        return srgb_to_linear(image)
    raise ValueError(f"unknown transfer function: {transfer}")


def encode_transfer(image: np.ndarray, transfer: str) -> np.ndarray:
    transfer = transfer.lower()
    if transfer in {"linear", "prophoto-linear"}:
        return np.ascontiguousarray(image.astype(np.float32))
    if transfer in {"srgb", "sRGB".lower()}:
        return linear_to_srgb(image)
    raise ValueError(f"unknown transfer function: {transfer}")
