from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from .blur_detection import blur_metrics
from .color import as_float32_image


def resize_float(image: np.ndarray, width: int, height: int) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    try:
        import cv2

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    except Exception:
        src = as_float32_image(image)
        if src.shape[0] == height and src.shape[1] == width:
            return np.ascontiguousarray(src)
        ys = np.linspace(0, src.shape[0] - 1, height, dtype=np.float32)
        xs = np.linspace(0, src.shape[1] - 1, width, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, src.shape[0] - 1)
        x1 = np.minimum(x0 + 1, src.shape[1] - 1)
        wy = (ys - y0)[:, None]
        wx = (xs - x0)[None, :]
        top = src[y0[:, None], x0[None, :]] * (1.0 - wx[..., None]) + src[y0[:, None], x1[None, :]] * wx[..., None]
        bottom = src[y1[:, None], x0[None, :]] * (1.0 - wx[..., None]) + src[y1[:, None], x1[None, :]] * wx[..., None]
        return (top * (1.0 - wy[..., None]) + bottom * wy[..., None]).astype(np.float32)


def lowpass(image: np.ndarray, sigma: float) -> np.ndarray:
    sigma = max(0.1, float(sigma))
    try:
        import cv2

        return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    except Exception:
        radius = max(1, int(round(sigma * 3.0)))
        coords = np.arange(radius * 2 + 1, dtype=np.float32) - radius
        kernel = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
        kernel /= kernel.sum()
        out = image.astype(np.float32)
        for axis in (0, 1):
            pad_width = [(0, 0), (0, 0), (0, 0)]
            pad_width[axis] = (radius, radius)
            padded = np.pad(out, pad_width, mode="reflect")
            filtered = np.zeros_like(out, dtype=np.float32)
            for i, weight in enumerate(kernel):
                slc = [slice(None), slice(None), slice(None)]
                slc[axis] = slice(i, i + out.shape[axis])
                filtered += padded[tuple(slc)] * weight
            out = filtered
        return out


def strength_from_score(score: float, minimum: float = 0.15, maximum: float = 1.0) -> float:
    value = (float(score) - 20.0) / 55.0
    return float(np.clip(minimum + (maximum - minimum) * value, 0.0, 1.0))


@dataclass
class GlobalReference:
    original: np.ndarray
    restored: np.ndarray
    width: int
    height: int
    full_width: int
    full_height: int
    global_strength: float
    correction_strength: float
    strength_mix: float
    fullres_strength_mix: float

    @classmethod
    def build(
        cls,
        original_image: np.ndarray,
        full_width: int,
        full_height: int,
        restore: Callable[[np.ndarray], np.ndarray],
        *,
        correction_strength: float,
        strength_mix: float,
        fullres_strength_mix: float,
    ) -> "GlobalReference":
        original = as_float32_image(original_image)
        try:
            restored = restore(original)
        except RuntimeError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            restored = original
        except Exception:
            restored = original

        restored = as_float32_image(restored)
        metrics = blur_metrics(original)
        return cls(
            original=original,
            restored=restored,
            width=original.shape[1],
            height=original.shape[0],
            full_width=full_width,
            full_height=full_height,
            global_strength=strength_from_score(float(metrics["blur_score"])),
            correction_strength=float(correction_strength),
            strength_mix=float(strength_mix),
            fullres_strength_mix=float(fullres_strength_mix),
        )

    def _ref_box(self, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
        rx0 = int(np.floor(x0 / self.full_width * self.width))
        ry0 = int(np.floor(y0 / self.full_height * self.height))
        rx1 = int(np.ceil(x1 / self.full_width * self.width))
        ry1 = int(np.ceil(y1 / self.full_height * self.height))
        rx0 = int(np.clip(rx0, 0, self.width - 1))
        ry0 = int(np.clip(ry0, 0, self.height - 1))
        rx1 = int(np.clip(max(rx1, rx0 + 1), 1, self.width))
        ry1 = int(np.clip(max(ry1, ry0 + 1), 1, self.height))
        return rx0, ry0, rx1, ry1

    def crops(self, x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        rx0, ry0, rx1, ry1 = self._ref_box(x0, y0, x1, y1)
        ref_original = resize_float(self.original[ry0:ry1, rx0:rx1], width, height)
        ref_restored = resize_float(self.restored[ry0:ry1, rx0:rx1], width, height)
        return ref_original, ref_restored

    def reference_tile_strength(self, x0: int, y0: int, x1: int, y1: int) -> float:
        rx0, ry0, rx1, ry1 = self._ref_box(x0, y0, x1, y1)
        crop = self.original[ry0:ry1, rx0:rx1]
        local_score = float(blur_metrics(crop)["blur_score"])
        local = strength_from_score(local_score)
        mix = np.clip(self.strength_mix, 0.0, 1.0)
        return float(self.global_strength * mix + local * (1.0 - mix))

    def tile_strength(self, original: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
        fullres_score = float(blur_metrics(original)["blur_score"])
        fullres = strength_from_score(fullres_score)
        reference = self.reference_tile_strength(x0, y0, x1, y1)
        mix = float(np.clip(self.fullres_strength_mix, 0.0, 1.0))
        return fullres * mix + reference * (1.0 - mix)

    def guide_tile(self, original_image: np.ndarray, predicted: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        original = as_float32_image(original_image)
        ref_original, ref_restored = self.crops(x0, y0, x1, y1, predicted.shape[1], predicted.shape[0])

        # Align only the low-frequency delta to the global reference. The tile model
        # still owns the high-frequency restoration, but large-scale brightness,
        # contrast, and restoration strength stay consistent across tile borders.
        sigma = max(1.0, min(predicted.shape[0], predicted.shape[1]) / 48.0)
        expected_delta = lowpass(ref_restored - ref_original, sigma)
        tile_delta = lowpass(predicted - original, sigma)
        corrected = predicted + (expected_delta - tile_delta) * self.correction_strength

        strength = self.tile_strength(original, x0, y0, x1, y1)
        return (original * (1.0 - strength) + corrected * strength).astype(np.float32)
