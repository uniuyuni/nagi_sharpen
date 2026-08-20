from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotionDeblurInfo:
    angle_deg: float
    length: int
    balance: float
    score: float


def rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722).astype(np.float32)


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(3, int(length) | 1)
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) * 0.5
    angle = math.radians(float(angle_deg))
    dx = math.cos(angle)
    dy = math.sin(angle)

    for t in np.linspace(-center, center, length, dtype=np.float32):
        x = center + dx * float(t)
        y = center + dy * float(t)
        x0 = int(math.floor(x))
        y0 = int(math.floor(y))
        wx = x - x0
        wy = y - y0
        for yy, y_weight in ((y0, 1.0 - wy), (y0 + 1, wy)):
            for xx, x_weight in ((x0, 1.0 - wx), (x0 + 1, wx)):
                if 0 <= xx < length and 0 <= yy < length:
                    kernel[yy, xx] += float(x_weight * y_weight)

    kernel /= max(float(kernel.sum()), 1e-6)
    return kernel


def psf_to_otf(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    otf = np.zeros(shape, dtype=np.float32)
    kh, kw = kernel.shape
    otf[:kh, :kw] = kernel
    otf = np.roll(otf, -kh // 2, axis=0)
    otf = np.roll(otf, -kw // 2, axis=1)
    return np.fft.fft2(otf)


def wiener_deconvolve_channel(channel: np.ndarray, kernel: np.ndarray, balance: float) -> np.ndarray:
    channel = np.asarray(channel, dtype=np.float32)
    mean = float(np.mean(channel))
    centered = channel - mean
    otf = psf_to_otf(kernel, channel.shape)
    spectrum = np.fft.fft2(centered)
    restored = np.fft.ifft2(np.conj(otf) * spectrum / (np.abs(otf) ** 2 + float(balance))).real
    return np.ascontiguousarray(restored.astype(np.float32) + mean)


def fft_convolve_reflect_channel(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    channel = np.asarray(channel, dtype=np.float32)
    pad = max(kernel.shape) * 2
    padded = np.pad(channel, pad, mode="reflect")
    otf = psf_to_otf(kernel, padded.shape)
    result = np.fft.ifft2(np.fft.fft2(padded) * otf).real.astype(np.float32)
    return np.ascontiguousarray(result[pad : pad + channel.shape[0], pad : pad + channel.shape[1]])


def edge_mask(luma: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    edge = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    scale = float(np.percentile(edge, 97)) if edge.size else 0.0
    if scale <= 1e-8:
        positive = edge[edge > 1e-8]
        scale = float(np.percentile(positive, 90)) if positive.size else 0.0
    if scale <= 1e-8:
        return np.zeros_like(edge, dtype=np.float32)
    mask = np.clip(edge / scale, 0.0, 1.0)
    return box_blur(mask, radius=3)


def box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    radius = int(radius)
    if radius <= 0:
        return image.astype(np.float32)
    padded = np.pad(image.astype(np.float32), radius, mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    size = radius * 2 + 1
    y0 = np.arange(image.shape[0])
    x0 = np.arange(image.shape[1])
    y1 = y0 + size
    x1 = x0 + size
    out = integral[y1[:, None], x1[None, :]]
    out -= integral[y0[:, None], x1[None, :]]
    out -= integral[y1[:, None], x0[None, :]]
    out += integral[y0[:, None], x0[None, :]]
    return (out / float(size * size)).astype(np.float32)


def sharpness_score(rgb: np.ndarray) -> float:
    luma = rgb_to_luma(rgb)
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    return float(np.mean(gx * gx + gy * gy))


def motion_wiener_deblur(
    rgb: np.ndarray,
    *,
    angle_deg: float,
    length: int = 15,
    balance: float = 0.006,
    amount: float = 0.85,
    max_residual: float = 0.18,
    edge_floor: float = 0.0,
    residual_highpass_radius: int | None = None,
    highlight_threshold: float = 0.94,
    highlight_suppression: float = 0.70,
) -> np.ndarray:
    original = np.ascontiguousarray(rgb.astype(np.float32))
    luma = rgb_to_luma(original)
    kernel = motion_kernel(length, angle_deg)
    restored_luma = wiener_deconvolve_channel(luma, kernel, balance=balance)
    residual = restored_luma - luma
    if residual_highpass_radius is not None and residual_highpass_radius > 0:
        residual = residual - box_blur(residual, radius=int(residual_highpass_radius))

    mask = np.clip(edge_floor + (1.0 - edge_floor) * edge_mask(luma), 0.0, 1.0)
    denom = max(1e-6, 1.0 - highlight_threshold)
    highlight = np.clip((luma - highlight_threshold) / denom, 0.0, 1.0)
    mask *= 1.0 - highlight_suppression * highlight

    residual = np.clip(residual * amount * mask, -max_residual, max_residual)
    return np.ascontiguousarray(original + residual[..., None], dtype=np.float32)


def motion_unsharp_deblur(
    rgb: np.ndarray,
    *,
    angle_deg: float,
    length: int = 15,
    amount: float = 1.8,
    max_residual: float = 0.12,
    edge_floor: float = 0.0,
    highlight_threshold: float = 0.94,
    highlight_suppression: float = 0.70,
) -> np.ndarray:
    original = np.ascontiguousarray(rgb.astype(np.float32))
    luma = rgb_to_luma(original)
    kernel = motion_kernel(length, angle_deg)
    blurred_luma = fft_convolve_reflect_channel(luma, kernel)
    residual = luma - blurred_luma

    mask = np.clip(edge_floor + (1.0 - edge_floor) * edge_mask(luma), 0.0, 1.0)
    denom = max(1e-6, 1.0 - highlight_threshold)
    highlight = np.clip((luma - highlight_threshold) / denom, 0.0, 1.0)
    mask *= 1.0 - highlight_suppression * highlight

    residual = np.clip(residual * amount * mask, -max_residual, max_residual)
    return np.ascontiguousarray(original + residual[..., None], dtype=np.float32)


def auto_motion_wiener_deblur(
    rgb: np.ndarray,
    *,
    angle_hint: float | None,
    length: int = 15,
    balance: float = 0.006,
    amount: float = 0.85,
    max_residual: float = 0.18,
    angle_step: int = 15,
    method: str = "unsharp",
    edge_floor: float = 0.0,
    residual_highpass_radius: int | None = None,
) -> tuple[np.ndarray, MotionDeblurInfo]:
    if angle_hint is None:
        angles = [float(angle) for angle in range(0, 180, max(1, int(angle_step)))]
    else:
        angles = [float((angle_hint + delta) % 180.0) for delta in (-12.0, 0.0, 12.0)]

    base_score = sharpness_score(rgb)
    best_image: np.ndarray | None = None
    best_info: MotionDeblurInfo | None = None

    for angle in angles:
        if method == "wiener":
            candidate = motion_wiener_deblur(
                rgb,
                angle_deg=angle,
                length=length,
                balance=balance,
                amount=amount,
                max_residual=max_residual,
                edge_floor=edge_floor,
                residual_highpass_radius=residual_highpass_radius,
            )
        elif method == "unsharp":
            candidate = motion_unsharp_deblur(
                rgb,
                angle_deg=angle,
                length=length,
                amount=amount,
                max_residual=max_residual,
                edge_floor=edge_floor,
            )
        else:
            raise ValueError(f"unknown motion deblur method: {method}")
        residual_mean = float(np.mean(np.abs(candidate - rgb)))
        score = sharpness_score(candidate) - base_score - residual_mean * 0.010
        if best_info is None or score > best_info.score:
            best_image = candidate
            best_info = MotionDeblurInfo(angle_deg=angle, length=int(length), balance=float(balance), score=float(score))

    if best_image is None or best_info is None:
        raise RuntimeError("motion deblur candidate selection failed")
    return best_image, best_info
