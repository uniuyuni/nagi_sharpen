from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .blur_detection import blur_metrics
from .color import as_float32_image


@dataclass(frozen=True)
class MotionFeatureReport:
    blur_score: float
    tenengrad: float
    high_frequency_ratio: float
    anisotropy: float
    motion_angle_deg: float | None
    directional_loss_ratio: float
    texture_coverage: float
    edge_concentration: float
    motion_likelihood: float
    defocus_likelihood: float
    edge_artifact_risk: float

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    arr = as_float32_image(rgb)
    gray = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    finite = gray[np.isfinite(gray)]
    if finite.size == 0:
        return np.zeros(gray.shape, dtype=np.float32)
    low, high = np.percentile(finite, [0.5, 99.5])
    scale = max(float(high - low), 1e-6)
    return np.clip((gray - low) / scale, 0.0, 1.0).astype(np.float32)


def _conv2(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    try:
        import cv2

        return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    except Exception:
        radius_y = kernel.shape[0] // 2
        radius_x = kernel.shape[1] // 2
        padded = np.pad(gray, ((radius_y, radius_y), (radius_x, radius_x)), mode="reflect")
        out = np.zeros_like(gray, dtype=np.float32)
        for yy in range(kernel.shape[0]):
            for xx in range(kernel.shape[1]):
                out += kernel[yy, xx] * padded[yy : yy + gray.shape[0], xx : xx + gray.shape[1]]
        return out


def _gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
    sy_kernel = sx_kernel.T
    return _conv2(gray, sx_kernel), _conv2(gray, sy_kernel)


def _motion_angle_from_gradients(gx: np.ndarray, gy: np.ndarray, anisotropy: float) -> float | None:
    if anisotropy <= 0.08:
        return None
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    gradient_angle = 0.5 * math.degrees(math.atan2(2.0 * jxy, jxx - jyy))
    return float((gradient_angle + 90.0) % 180.0)


def _directional_loss_ratio(gx: np.ndarray, gy: np.ndarray, motion_angle_deg: float | None) -> float:
    if motion_angle_deg is None:
        return 1.0
    theta = math.radians(float(motion_angle_deg))
    along = gx * math.cos(theta) + gy * math.sin(theta)
    perp = -gx * math.sin(theta) + gy * math.cos(theta)
    along_energy = float(np.mean(along * along))
    perp_energy = float(np.mean(perp * perp))
    return float(perp_energy / max(along_energy, 1e-12))


def _texture_distribution(energy: np.ndarray, cell_size: int = 32) -> tuple[float, float]:
    height, width = energy.shape
    if height < 8 or width < 8:
        return 0.0, 1.0
    cell_size = max(8, min(cell_size, height, width))
    cells: list[float] = []
    for y in range(0, height - cell_size + 1, cell_size):
        for x in range(0, width - cell_size + 1, cell_size):
            cells.append(float(np.mean(energy[y : y + cell_size, x : x + cell_size])))
    if not cells:
        cells = [float(np.mean(energy))]
    arr = np.array(cells, dtype=np.float64)
    threshold = max(2.5e-5, float(np.median(arr) * 1.5), float(np.mean(arr) * 0.20))
    coverage = float(np.mean(arr > threshold))
    total = float(np.sum(arr))
    if total <= 1e-12:
        return coverage, 1.0
    top_count = max(1, int(math.ceil(arr.size * 0.10)))
    edge_concentration = float(np.sum(np.sort(arr)[-top_count:]) / total)
    return coverage, edge_concentration


def motion_features(rgb: np.ndarray) -> MotionFeatureReport:
    base = blur_metrics(rgb)
    gray = _to_gray(rgb)
    gx, gy = _gradients(gray)
    energy = gx * gx + gy * gy

    blur_score = float(base["blur_score"])
    tenengrad = float(base["tenengrad"])
    high_frequency_ratio = float(base["high_frequency_ratio"])
    anisotropy = float(base["anisotropy"])
    motion_angle = _motion_angle_from_gradients(gx, gy, anisotropy)
    directional_ratio = _directional_loss_ratio(gx, gy, motion_angle)
    texture_coverage, edge_concentration = _texture_distribution(energy)

    loss_term = float(np.clip((math.log2(max(directional_ratio, 1e-6)) - 0.45) / 2.8, 0.0, 1.0))
    coverage_term = float(np.clip((texture_coverage - 0.12) / 0.48, 0.0, 1.0))
    distributed_term = float(np.clip((0.82 - edge_concentration) / 0.50, 0.0, 1.0))
    signal_term = float(np.clip((tenengrad - 0.00008) / 0.00055, 0.0, 1.0))
    direction_term = float(np.clip((anisotropy - 0.08) / 0.55, 0.0, 1.0))
    blur_term = float(0.35 + 0.65 * np.clip((blur_score - 25.0) / 60.0, 0.0, 1.0))

    motion_likelihood = 100.0 * loss_term * coverage_term * distributed_term * signal_term
    motion_likelihood *= 0.45 + 0.35 * direction_term + 0.20 * blur_term
    motion_likelihood = float(np.clip(motion_likelihood, 0.0, 100.0))

    isotropic_term = float(np.clip((0.16 - anisotropy) / 0.16, 0.0, 1.0))
    low_texture_term = float(np.clip((0.00022 - tenengrad) / 0.00022, 0.0, 1.0))
    low_hf_term = float(np.clip((0.030 - high_frequency_ratio) / 0.030, 0.0, 1.0))
    defocus_likelihood = float(np.clip(100.0 * max(isotropic_term, low_texture_term, low_hf_term) * np.clip(blur_score / 70.0, 0.0, 1.0), 0.0, 100.0))

    edge_artifact_risk = float(np.clip(100.0 * np.clip((edge_concentration - 0.50) / 0.45, 0.0, 1.0) * (1.0 - coverage_term), 0.0, 100.0))

    return MotionFeatureReport(
        blur_score=blur_score,
        tenengrad=tenengrad,
        high_frequency_ratio=high_frequency_ratio,
        anisotropy=anisotropy,
        motion_angle_deg=motion_angle,
        directional_loss_ratio=directional_ratio,
        texture_coverage=texture_coverage,
        edge_concentration=edge_concentration,
        motion_likelihood=motion_likelihood,
        defocus_likelihood=defocus_likelihood,
        edge_artifact_risk=edge_artifact_risk,
    )


def classify_motion_features(report: MotionFeatureReport, min_likelihood: float = 25.0) -> str:
    if report.motion_likelihood >= min_likelihood and report.edge_artifact_risk < 55.0:
        return "motion_candidate"
    if report.defocus_likelihood >= 45.0:
        return "defocus_or_low_texture"
    if report.blur_score < 45.0 and report.motion_likelihood < 12.0:
        return "sharp_or_ok"
    return "uncertain"
