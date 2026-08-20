from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .color import as_float32_image
from .image_io import ImageSource, open_image_source


@dataclass(frozen=True)
class BlurReport:
    width: int
    height: int
    laplacian_variance: float
    tenengrad: float
    high_frequency_ratio: float
    anisotropy: float
    estimated_motion_angle_deg: float | None
    blur_score: float

    @property
    def is_blurry(self) -> bool:
        return self.blur_score >= 45.0


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    arr = as_float32_image(rgb)
    gray = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
    finite = gray[np.isfinite(gray)]
    if finite.size == 0:
        return np.zeros(gray.shape, dtype=np.float32)
    low, high = np.percentile(finite, [0.5, 99.5])
    scale = max(float(high - low), 1e-6)
    return ((gray - low) / scale).astype(np.float32)


def _conv2(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    try:
        import cv2

        return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    except Exception:
        padded = np.pad(gray, 1, mode="reflect")
        out = np.zeros_like(gray, dtype=np.float32)
        for yy in range(kernel.shape[0]):
            for xx in range(kernel.shape[1]):
                out += kernel[yy, xx] * padded[yy : yy + gray.shape[0], xx : xx + gray.shape[1]]
        return out


def blur_metrics(rgb: np.ndarray) -> dict[str, float | None]:
    gray = _to_gray(rgb)
    lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    sx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
    sy_kernel = sx_kernel.T

    lap = _conv2(gray, lap_kernel)
    gx = _conv2(gray, sx_kernel)
    gy = _conv2(gray, sy_kernel)

    lap_var = float(np.var(lap))
    tenengrad = float(np.mean(gx * gx + gy * gy))

    fft = np.fft.rfft2(gray - np.mean(gray))
    power = np.abs(fft) ** 2
    yy = np.fft.fftfreq(gray.shape[0])[:, None]
    xx = np.fft.rfftfreq(gray.shape[1])[None, :]
    radius = np.sqrt(xx * xx + yy * yy)
    high = power[radius > 0.18].sum()
    total = power[radius > 0.01].sum() + 1e-12
    high_frequency_ratio = float(high / total)

    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    trace = jxx + jyy + 1e-12
    delta = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    anisotropy = float(delta / trace)

    angle = None
    if anisotropy > 0.12:
        edge_angle = 0.5 * np.degrees(np.arctan2(2.0 * jxy, jxx - jyy))
        angle = float((edge_angle + 90.0) % 180.0)

    # These thresholds are intentionally conservative and resolution-independent enough
    # for routing decisions; they are not meant to replace a calibrated camera test.
    lap_term = 1.0 - np.clip(lap_var / 0.0018, 0.0, 1.0)
    ten_term = 1.0 - np.clip(tenengrad / 0.0025, 0.0, 1.0)
    freq_term = 1.0 - np.clip(high_frequency_ratio / 0.34, 0.0, 1.0)
    blur_score = float(np.clip((0.45 * lap_term + 0.35 * ten_term + 0.20 * freq_term) * 100.0, 0.0, 100.0))

    return {
        "laplacian_variance": lap_var,
        "tenengrad": tenengrad,
        "high_frequency_ratio": high_frequency_ratio,
        "anisotropy": anisotropy,
        "estimated_motion_angle_deg": angle,
        "blur_score": blur_score,
    }


def detect_blur(path: str | Path, sample_max_size: int = 2048) -> BlurReport:
    with open_image_source(path) as source:
        return detect_blur_from_source(source, sample_max_size=sample_max_size)


def detect_blur_from_source(source: ImageSource, sample_max_size: int = 2048) -> BlurReport:
    sample = source.read_resized(max_size=sample_max_size)
    metrics = blur_metrics(sample)
    return BlurReport(
        width=source.width,
        height=source.height,
        laplacian_variance=float(metrics["laplacian_variance"]),
        tenengrad=float(metrics["tenengrad"]),
        high_frequency_ratio=float(metrics["high_frequency_ratio"]),
        anisotropy=float(metrics["anisotropy"]),
        estimated_motion_angle_deg=metrics["estimated_motion_angle_deg"],
        blur_score=float(metrics["blur_score"]),
    )


def local_blur_strength(rgb: np.ndarray, minimum: float = 0.15, maximum: float = 1.0) -> float:
    score = float(blur_metrics(rgb)["blur_score"])
    # Keep very sharp areas close to the source image, and deblur heavily blurred tiles.
    value = (score - 20.0) / 55.0
    return float(np.clip(minimum + (maximum - minimum) * value, 0.0, 1.0))
