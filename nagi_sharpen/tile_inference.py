from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import nn

from .blur_detection import BlurReport, detect_blur_from_source
from .color import decode_transfer, encode_transfer
from .expression import apply_expression_refinement
from .image_io import ArrayImageSource, ImageSource, open_image_source, save_rgb_array
from .models import ClassicalDeblurModule, load_checkpoint
from .reference import GlobalReference


@dataclass
class DeblurConfig:
    tile_size: int | None = None
    overlap: int = 96
    context: int = 32
    device: str = "auto"
    gpu_memory_mb: int | None = None
    amp: bool = True
    classical: bool = False
    classical_amount: float = 0.65
    use_reference: bool = True
    reference_max_size: int = 1024
    reference_correction_strength: float = 0.75
    reference_strength_mix: float = 0.70
    fullres_strength_mix: float = 0.75
    residual_scale: float = 1.0
    max_residual: float | None = None
    artifact_safe: bool = False
    artifact_edge_suppression: float = 0.45
    artifact_highlight_threshold: float = 0.92
    artifact_highlight_suppression: float = 0.65
    adaptive_residual_amount: float = 0.0
    adaptive_residual_radius: int = 6
    adaptive_residual_percentile: float = 92.0
    adaptive_residual_max_scale: float = 1.35
    adaptive_blur_weight: float = 0.0
    adaptive_blur_radius: int = 4
    adaptive_blur_percentile: float = 90.0
    defocus_map_amount: float = 0.0
    defocus_map_radius: int = 7
    defocus_map_percentile: float = 90.0
    defocus_map_max_scale: float = 1.20
    defocus_map_detail_weight: float = 0.0
    detail_boost_amount: float = 0.0
    detail_boost_radius: int = 2
    detail_boost_threshold: float = 0.10
    detail_boost_max_residual: float | None = None
    detail_boost_residual_weight: float = 0.0
    detail_boost_soft_edge_suppression: float = 0.0
    local_contrast_amount: float = 0.0
    local_contrast_radius: int = 8
    local_contrast_max_residual: float | None = None
    local_contrast_defocus_weight: float = 0.0
    local_contrast_residual_weight: float = 0.0
    soft_edge_refine_amount: float = 0.0
    soft_edge_refine_radius: int = 2
    soft_edge_refine_max_residual: float | None = None
    soft_edge_refine_defocus_weight: float = 0.0
    soft_edge_refine_halo_suppression: float = 0.0
    soft_edge_tone_amount: float = 0.0
    soft_edge_tone_radius: int = 3
    soft_edge_tone_max_delta: float | None = None
    soft_edge_tone_defocus_weight: float = 0.0
    soft_edge_tone_halo_suppression: float = 0.0
    dark_halo_guard_amount: float = 0.0
    dark_halo_guard_max_darken: float = 0.02
    dark_halo_guard_radius: int = 2
    dark_halo_guard_defocus_weight: float = 0.0
    petal_texture_amount: float = 0.0
    petal_texture_max_delta: float = 0.018
    petal_texture_spacing: float = 11.0
    petal_texture_angle_deg: float = -16.0
    petal_texture_luma_min: float = 0.34
    petal_texture_pink_threshold: float = 0.035
    petal_texture_mask_blur_radius: int = 4
    petal_texture_defocus_weight: float = 0.75
    petal_texture_soft_edge_weight: float = 0.35
    petal_edge_clarity_amount: float = 0.0
    petal_edge_clarity_radius: int = 3
    petal_edge_clarity_max_delta: float = 0.030
    petal_edge_clarity_soft_edge_weight: float = 0.85
    petal_detail_amount: float = 0.0
    petal_detail_max_delta: float = 0.018
    petal_detail_scale: float = 40.0
    petal_detail_fine_scale: float = 18.0
    petal_detail_edge_suppression: float = 0.55
    petal_detail_luma_mix: float = 0.65
    petal_detail_chroma_mix: float = 0.0
    expression_detail_amount: float = 0.0
    expression_detail_max_delta: float = 0.016
    expression_detail_scale: float = 26.0
    expression_detail_fine_scale: float = 10.0
    expression_detail_chroma_mix: float = 0.0
    expression_detail_petal_weight: float = 1.0
    expression_detail_defocus_weight: float = 0.55
    expression_detail_soft_edge_weight: float = 0.85
    expression_detail_edge_suppression: float = 0.55
    expression_detail_petal_floor: float = 0.20
    expression_detail_neutral_suppression: float = 0.0
    input_transfer: str = "linear"
    output_transfer: str = "linear"
    convert_to_srgb: bool = False
    output_quality: int = 95
    prefer_vips: bool = True
    verbose: bool = True


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def choose_device(requested: str, gpu_memory_mb: int | None) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    # A literal 8 MB device cannot hold the PyTorch runtime context. Fall back to CPU
    # instead of failing after allocating CUDA/MPS state.
    if gpu_memory_mb is not None and gpu_memory_mb < 256:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def auto_tile_size(device: torch.device, gpu_memory_mb: int | None, classical: bool) -> int:
    if gpu_memory_mb is None:
        if device.type == "cpu":
            return 512
        if classical:
            return 1024
        return 768

    if device.type == "cpu":
        return 384 if gpu_memory_mb < 256 else 512

    bytes_per_pixel = 80 if classical else 240
    usable = max(gpu_memory_mb * 1024 * 1024 * 0.45, 64 * 1024 * 1024)
    side = int(math.sqrt(usable / bytes_per_pixel))
    side = max(128, min(1536, side))
    return max(64, side - side % 32)


def tile_positions(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    step = max(1, tile_size - overlap)
    values = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if values[-1] != last:
        values.append(last)
    return values


def iter_tiles(width: int, height: int, tile_size: int, overlap: int) -> Iterator[Tile]:
    xs = tile_positions(width, tile_size, overlap)
    ys = tile_positions(height, tile_size, overlap)
    for y in ys:
        for x in xs:
            yield Tile(x, y, min(width, x + tile_size), min(height, y + tile_size))


def blend_window(tile: Tile, width: int, height: int, overlap: int) -> np.ndarray:
    h, w = tile.height, tile.width
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp = max(1, overlap)

    if tile.x0 > 0:
        n = min(ramp, w)
        wx[:n] *= np.linspace(0.001, 1.0, n, dtype=np.float32)
    if tile.x1 < width:
        n = min(ramp, w)
        wx[-n:] *= np.linspace(1.0, 0.001, n, dtype=np.float32)
    if tile.y0 > 0:
        n = min(ramp, h)
        wy[:n] *= np.linspace(0.001, 1.0, n, dtype=np.float32)
    if tile.y1 < height:
        n = min(ramp, h)
        wy[-n:] *= np.linspace(1.0, 0.001, n, dtype=np.float32)

    return wy[:, None] * wx[None, :]


def numpy_to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.ascontiguousarray(rgb)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    return tensor.to(device)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    return np.ascontiguousarray(arr.astype(np.float32))


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _edge_strength(luma: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    edge = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    scale = float(np.percentile(edge, 95)) if edge.size else 0.0
    if scale <= 1e-8:
        return np.zeros_like(edge, dtype=np.float32)
    return np.clip(edge / scale, 0.0, 1.0).astype(np.float32)


def _raw_edge_strength(luma: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(luma, dtype=np.float32)
    gy = np.zeros_like(luma, dtype=np.float32)
    gx[:, 1:-1] = 0.5 * (luma[:, 2:] - luma[:, :-2])
    gy[1:-1, :] = 0.5 * (luma[2:, :] - luma[:-2, :])
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


def _box_blur_gray(gray: np.ndarray, radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    kernel = radius * 2 + 1
    padded = np.pad(gray.astype(np.float32), ((radius, radius), (radius, radius)), mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")
    blurred = (
        integral[kernel:, kernel:]
        - integral[:-kernel, kernel:]
        - integral[kernel:, :-kernel]
        + integral[:-kernel, :-kernel]
    ) / float(kernel * kernel)
    return np.ascontiguousarray(blurred, dtype=np.float32)


def _residual_activity(original: np.ndarray, prediction: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    residual_luma = np.abs(_luma(prediction - original)).astype(np.float32)
    if int(cfg.adaptive_residual_radius) > 0:
        residual_luma = _box_blur_gray(residual_luma, int(cfg.adaptive_residual_radius))
    percentile = float(np.clip(cfg.adaptive_residual_percentile, 50.0, 99.9))
    scale = float(np.percentile(residual_luma, percentile)) if residual_luma.size else 0.0
    if scale <= 1e-8:
        return np.zeros_like(residual_luma, dtype=np.float32)
    return np.clip(residual_luma / scale, 0.0, 1.0).astype(np.float32)


def _soft_blur_activity(original: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    luma = _luma(original).astype(np.float32)
    fine = _edge_strength(luma)
    radius = max(1, int(cfg.adaptive_blur_radius))
    coarse = _edge_strength(_box_blur_gray(luma, radius))
    soft = coarse * (1.0 - fine)
    percentile = float(np.clip(cfg.adaptive_blur_percentile, 50.0, 99.9))
    scale = float(np.percentile(soft, percentile)) if soft.size else 0.0
    if scale <= 1e-8:
        return np.zeros_like(soft, dtype=np.float32)
    return np.clip(soft / scale, 0.0, 1.0).astype(np.float32)


def _defocus_activity(original: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    luma = _luma(original).astype(np.float32)
    radius = max(1, int(cfg.defocus_map_radius))
    broad = np.abs(luma - _box_blur_gray(luma, radius * 2))
    fine = _raw_edge_strength(luma)
    fine = _box_blur_gray(fine, max(1, radius // 3))

    broad_scale = float(np.percentile(broad, float(np.clip(cfg.defocus_map_percentile, 50.0, 99.9)))) if broad.size else 0.0
    fine_scale = float(np.percentile(fine, 95.0)) if fine.size else 0.0
    if broad_scale <= 1e-8:
        return np.zeros_like(luma, dtype=np.float32)

    broad_activity = np.clip(broad / broad_scale, 0.0, 1.0)
    if fine_scale > 1e-8:
        fine_activity = np.clip(fine / fine_scale, 0.0, 1.0)
        broad_activity *= (1.0 - fine_activity * 0.85)

    broad_activity = _box_blur_gray(broad_activity.astype(np.float32), max(1, radius // 2))
    return np.clip(broad_activity, 0.0, 1.0).astype(np.float32)


def defocus_activity_map(image: np.ndarray, cfg: DeblurConfig | None = None) -> np.ndarray:
    return _defocus_activity(image, cfg or DeblurConfig())


def _soft_edge_activity(original: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    luma = _luma(original).astype(np.float32)
    radius = max(1, int(cfg.soft_edge_refine_radius))
    broad_edge = _raw_edge_strength(_box_blur_gray(luma, radius * 3))
    fine_edge = _raw_edge_strength(luma)
    broad_scale = float(np.percentile(broad_edge, 92.0)) if broad_edge.size else 0.0
    fine_scale = float(np.percentile(fine_edge, 96.0)) if fine_edge.size else 0.0
    if broad_scale <= 1e-8:
        return np.zeros_like(luma, dtype=np.float32)
    activity = np.clip(broad_edge / broad_scale, 0.0, 1.0)
    if fine_scale > 1e-8:
        fine = np.clip(fine_edge / fine_scale, 0.0, 1.0)
        activity *= 1.0 - fine * 0.45
    if cfg.soft_edge_refine_defocus_weight > 0.0:
        defocus = _defocus_activity(original, cfg)
        activity = np.maximum(activity, defocus * float(cfg.soft_edge_refine_defocus_weight))
    return np.clip(_box_blur_gray(activity.astype(np.float32), radius), 0.0, 1.0).astype(np.float32)


def stabilize_prediction(original: np.ndarray, prediction: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    residual = prediction - original
    if cfg.max_residual is not None:
        residual = np.clip(residual, -float(cfg.max_residual), float(cfg.max_residual))

    scale = np.full(original.shape[:2], float(cfg.residual_scale), dtype=np.float32)
    if cfg.adaptive_residual_amount > 0.0:
        activity = _residual_activity(original, prediction, cfg)
        if cfg.adaptive_blur_weight > 0.0:
            blur_activity = _soft_blur_activity(original, cfg)
            activity = np.maximum(activity, blur_activity * float(cfg.adaptive_blur_weight)).astype(np.float32)
        adaptive = 1.0 + float(cfg.adaptive_residual_amount) * activity
        adaptive = np.minimum(adaptive, float(cfg.adaptive_residual_max_scale))
        scale *= adaptive.astype(np.float32)
    if cfg.defocus_map_amount > 0.0:
        defocus = _defocus_activity(original, cfg)
        defocus_scale = 1.0 + float(cfg.defocus_map_amount) * defocus
        defocus_scale = np.minimum(defocus_scale, float(cfg.defocus_map_max_scale))
        scale *= defocus_scale.astype(np.float32)
    if cfg.artifact_safe:
        luma = _luma(original).astype(np.float32)
        edge = _edge_strength(luma)
        edge_atten = 1.0 - float(cfg.artifact_edge_suppression) * edge

        denom = max(1e-6, 1.0 - float(cfg.artifact_highlight_threshold))
        highlight = np.clip((luma - float(cfg.artifact_highlight_threshold)) / denom, 0.0, 1.0)
        highlight_atten = 1.0 - float(cfg.artifact_highlight_suppression) * highlight
        scale *= np.clip(edge_atten * highlight_atten, 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(original + residual * scale[..., None], dtype=np.float32)


def _box_blur_rgb(rgb: np.ndarray, radius: int) -> np.ndarray:
    radius = max(1, int(radius))
    kernel = radius * 2 + 1
    padded = np.pad(rgb.astype(np.float32), ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    integral = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0), (0, 0)), mode="constant")
    blurred = (
        integral[kernel:, kernel:]
        - integral[:-kernel, kernel:]
        - integral[kernel:, :-kernel]
        + integral[:-kernel, :-kernel]
    ) / float(kernel * kernel)
    return np.ascontiguousarray(blurred, dtype=np.float32)


def _coordinate_value_noise(xx: np.ndarray, yy: np.ndarray, cell: float, seed: float) -> np.ndarray:
    cell = max(1.0, float(cell))
    gx = np.floor(xx / cell).astype(np.float32)
    gy = np.floor(yy / cell).astype(np.float32)
    fx = xx / cell - gx
    fy = yy / cell - gy
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)

    def h(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        v = np.sin(ix * 127.1 + iy * 311.7 + seed) * 43758.5453
        return (v - np.floor(v)).astype(np.float32)

    v00 = h(gx, gy)
    v10 = h(gx + 1.0, gy)
    v01 = h(gx, gy + 1.0)
    v11 = h(gx + 1.0, gy + 1.0)
    top = v00 * (1.0 - sx) + v10 * sx
    bottom = v01 * (1.0 - sx) + v11 * sx
    return (top * (1.0 - sy) + bottom * sy).astype(np.float32) * 2.0 - 1.0


def apply_detail_boost(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.detail_boost_amount)
    if amount <= 0.0:
        return restored

    low = _box_blur_rgb(restored, cfg.detail_boost_radius)
    detail = restored - low
    if cfg.detail_boost_max_residual is not None:
        limit = float(cfg.detail_boost_max_residual)
        detail = np.clip(detail, -limit, limit)

    edge = _edge_strength(_luma(original))
    threshold = max(1e-6, float(cfg.detail_boost_threshold))
    mask = np.clip(edge / threshold, 0.0, 1.0).astype(np.float32)
    if cfg.detail_boost_residual_weight > 0.0:
        activity = _residual_activity(original, restored, cfg)
        if cfg.adaptive_blur_weight > 0.0:
            blur_activity = _soft_blur_activity(original, cfg)
            activity = np.maximum(activity, blur_activity * float(cfg.adaptive_blur_weight)).astype(np.float32)
        mask = np.maximum(mask, activity * float(cfg.detail_boost_residual_weight)).astype(np.float32)
    if cfg.defocus_map_detail_weight > 0.0:
        defocus = _defocus_activity(original, cfg)
        mask = np.maximum(mask, defocus * float(cfg.defocus_map_detail_weight)).astype(np.float32)
    if cfg.detail_boost_soft_edge_suppression > 0.0:
        soft_edge = _soft_edge_activity(original, cfg)
        mask *= 1.0 - np.clip(soft_edge * float(cfg.detail_boost_soft_edge_suppression), 0.0, 0.95)
    boosted = restored + detail * amount * (0.30 + 0.70 * mask[..., None])
    return np.ascontiguousarray(boosted, dtype=np.float32)


def apply_local_contrast_boost(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.local_contrast_amount)
    if amount <= 0.0:
        return restored

    low = _box_blur_rgb(restored, cfg.local_contrast_radius)
    contrast = restored - low
    if cfg.local_contrast_max_residual is not None:
        limit = float(cfg.local_contrast_max_residual)
        contrast = np.clip(contrast, -limit, limit)

    mask = np.zeros(original.shape[:2], dtype=np.float32)
    if cfg.local_contrast_defocus_weight > 0.0:
        mask = np.maximum(mask, _defocus_activity(original, cfg) * float(cfg.local_contrast_defocus_weight))
    if cfg.local_contrast_residual_weight > 0.0:
        mask = np.maximum(mask, _residual_activity(original, restored, cfg) * float(cfg.local_contrast_residual_weight))
    if cfg.local_contrast_defocus_weight <= 0.0 and cfg.local_contrast_residual_weight <= 0.0:
        mask[:] = 1.0
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    boosted = restored + contrast * amount * mask[..., None]
    return np.ascontiguousarray(boosted, dtype=np.float32)


def apply_soft_edge_refine(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.soft_edge_refine_amount)
    if amount <= 0.0:
        return restored

    low = _box_blur_rgb(restored, cfg.soft_edge_refine_radius)
    detail = restored - low
    if cfg.soft_edge_refine_max_residual is not None:
        limit = float(cfg.soft_edge_refine_max_residual)
        detail = np.clip(detail, -limit, limit)
    halo_suppression = float(cfg.soft_edge_refine_halo_suppression)
    if halo_suppression > 0.0:
        luma = _luma(restored).astype(np.float32)
        low_luma = _luma(low).astype(np.float32)
        contrast = low_luma - luma
        scale = float(np.percentile(np.abs(contrast), 92.0)) if contrast.size else 0.0
        if scale > 1e-8:
            dark_side = np.clip(contrast / scale, 0.0, 1.0)
            bright_side = np.clip(-contrast / scale, 0.0, 1.0)
            detail_luma = _luma(detail)
            dark_halo = (detail_luma < 0.0).astype(np.float32) * dark_side
            bright_halo = (detail_luma > 0.0).astype(np.float32) * bright_side * 0.35
            attenuation = 1.0 - np.clip(halo_suppression * (dark_halo + bright_halo), 0.0, 0.85)
            detail = detail * attenuation[..., None]
    mask = _soft_edge_activity(original, cfg)
    refined = restored + detail * amount * mask[..., None]
    return np.ascontiguousarray(refined, dtype=np.float32)


def apply_soft_edge_tone_refine(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.soft_edge_tone_amount)
    if amount <= 0.0:
        return restored

    luma = _luma(restored).astype(np.float32)
    radius = max(1, int(cfg.soft_edge_tone_radius))
    low = _box_blur_gray(luma, radius)
    detail = luma - low
    delta = detail * amount
    if cfg.soft_edge_tone_max_delta is not None:
        limit = float(cfg.soft_edge_tone_max_delta)
        delta = np.clip(delta, -limit, limit)

    halo_suppression = float(cfg.soft_edge_tone_halo_suppression)
    if halo_suppression > 0.0:
        scale = float(np.percentile(np.abs(detail), 92.0)) if detail.size else 0.0
        if scale > 1e-8:
            dark_side = np.clip((low - luma) / scale, 0.0, 1.0)
            bright_side = np.clip((luma - low) / scale, 0.0, 1.0)
            dark_halo = (delta < 0.0).astype(np.float32) * dark_side
            bright_halo = (delta > 0.0).astype(np.float32) * bright_side * 0.20
            halo = dark_halo * 1.45 + bright_halo
            delta *= 1.0 - np.clip(halo_suppression * halo, 0.0, 0.97)

    mask = _soft_edge_activity(original, cfg)
    if cfg.soft_edge_tone_defocus_weight > 0.0:
        mask = np.maximum(mask, _defocus_activity(original, cfg) * float(cfg.soft_edge_tone_defocus_weight))
    delta *= np.clip(mask, 0.0, 1.0)

    new_luma = np.maximum(luma + delta, 0.0)
    ratio = np.ones_like(luma, dtype=np.float32)
    valid = luma > 1e-6
    ratio[valid] = np.clip(new_luma[valid] / luma[valid], 0.75, 1.25)
    refined = restored * ratio[..., None]
    if np.any(~valid):
        refined[~valid] = restored[~valid] + delta[~valid, None]
    return np.ascontiguousarray(refined, dtype=np.float32)


def apply_dark_halo_guard(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.dark_halo_guard_amount)
    if amount <= 0.0:
        return restored

    original_luma = _luma(original).astype(np.float32)
    restored_luma = _luma(restored).astype(np.float32)
    excess_darken = original_luma - restored_luma - float(cfg.dark_halo_guard_max_darken)
    excess_darken = np.maximum(excess_darken, 0.0).astype(np.float32)
    if not np.any(excess_darken > 0.0):
        return restored

    mask = _soft_edge_activity(original, cfg)
    if cfg.dark_halo_guard_defocus_weight > 0.0:
        mask = np.maximum(mask, _defocus_activity(original, cfg) * float(cfg.dark_halo_guard_defocus_weight))
    mask = _box_blur_gray(np.clip(mask, 0.0, 1.0).astype(np.float32), cfg.dark_halo_guard_radius)

    correction = excess_darken * np.clip(mask * amount, 0.0, 1.0)
    guarded_luma = restored_luma + correction
    ratio = np.ones_like(restored_luma, dtype=np.float32)
    valid = restored_luma > 1e-6
    ratio[valid] = np.clip(guarded_luma[valid] / restored_luma[valid], 1.0, 1.20)
    guarded = restored * ratio[..., None]
    if np.any(~valid):
        guarded[~valid] = restored[~valid] + correction[~valid, None]
    return np.ascontiguousarray(guarded, dtype=np.float32)


def _petal_texture_mask(original: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    luma = _luma(original).astype(np.float32)
    red = original[..., 0].astype(np.float32)
    green = original[..., 1].astype(np.float32)
    blue = original[..., 2].astype(np.float32)

    luma_softness = 0.10
    bright = np.clip((luma - float(cfg.petal_texture_luma_min)) / luma_softness, 0.0, 1.0)
    pinkness = np.maximum(red - green, ((red + blue) * 0.5) - green)
    pink = np.clip(pinkness / max(1e-6, float(cfg.petal_texture_pink_threshold)), 0.0, 1.0)

    mask = bright * pink
    if cfg.petal_texture_defocus_weight > 0.0:
        defocus = _defocus_activity(original, cfg)
        mask *= np.clip(0.25 + defocus * float(cfg.petal_texture_defocus_weight), 0.0, 1.0)
    if cfg.petal_texture_soft_edge_weight > 0.0:
        mask = np.maximum(mask, _soft_edge_activity(original, cfg) * pink * float(cfg.petal_texture_soft_edge_weight))

    radius = int(cfg.petal_texture_mask_blur_radius)
    if radius > 0:
        mask = _box_blur_gray(mask.astype(np.float32), radius)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def apply_petal_texture_synthesis(
    original: np.ndarray,
    restored: np.ndarray,
    cfg: DeblurConfig,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    amount = float(cfg.petal_texture_amount)
    if amount <= 0.0:
        return restored

    mask = _petal_texture_mask(original, cfg)
    if not np.any(mask > 1e-4):
        return restored

    height, width = mask.shape
    y0, x0 = int(origin[1]), int(origin[0])
    yy, xx = np.mgrid[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
    spacing = max(3.0, float(cfg.petal_texture_spacing))

    texture = _coordinate_value_noise(xx, yy, spacing * 1.7, 17.0) * 0.70
    texture += _coordinate_value_noise(xx, yy, spacing * 3.8, 73.0) * 0.30
    texture = texture.astype(np.float32)

    fine_gate = 1.0 - np.clip(_edge_strength(_luma(original)) * 0.55, 0.0, 0.85)
    delta = texture * amount * float(cfg.petal_texture_max_delta) * mask * fine_gate

    pink_axis = np.stack(
        [
            np.full_like(delta, 1.00),
            np.full_like(delta, 0.56),
            np.full_like(delta, 0.82),
        ],
        axis=-1,
    ).astype(np.float32)
    luma_axis = np.ones_like(pink_axis, dtype=np.float32)
    color_axis = luma_axis * 0.72 + pink_axis * 0.28
    synthesized = restored + delta[..., None] * color_axis
    return np.ascontiguousarray(synthesized, dtype=np.float32)


def apply_petal_detail_generation(
    original: np.ndarray,
    restored: np.ndarray,
    cfg: DeblurConfig,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    amount = float(cfg.petal_detail_amount)
    if amount <= 0.0:
        return restored

    mask = _petal_texture_mask(original, cfg)
    if not np.any(mask > 1e-4):
        return restored

    height, width = mask.shape
    y0, x0 = int(origin[1]), int(origin[0])
    yy, xx = np.mgrid[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
    scale = max(4.0, float(cfg.petal_detail_scale))
    broad = _coordinate_value_noise(xx, yy, scale * 1.9, 181.0)
    mid = _coordinate_value_noise(xx, yy, scale, 263.0)
    texture = broad * 0.62 + mid * 0.38
    texture = np.clip(texture * 0.85, -0.75, 0.75).astype(np.float32)

    original_luma = _luma(original).astype(np.float32)
    restored_luma = _luma(restored).astype(np.float32)
    flat_gate = 1.0 - np.clip(_edge_strength(original_luma) * float(cfg.petal_detail_edge_suppression), 0.0, 0.90)
    highlight_gate = np.clip((1.20 - original_luma) / 0.45, 0.20, 1.0)
    detail_mask = np.clip(mask * flat_gate * highlight_gate, 0.0, 1.0).astype(np.float32)

    delta = texture * amount * float(cfg.petal_detail_max_delta) * detail_mask
    new_luma = np.maximum(restored_luma + delta * float(cfg.petal_detail_luma_mix), 0.0)
    ratio = np.ones_like(restored_luma, dtype=np.float32)
    valid = restored_luma > 1e-6
    ratio[valid] = np.clip(new_luma[valid] / restored_luma[valid], 0.72, 1.32)
    generated = restored * ratio[..., None]
    if np.any(~valid):
        generated[~valid] = restored[~valid] + delta[~valid, None]

    chroma = float(cfg.petal_detail_chroma_mix)
    if chroma > 0.0:
        petal_axis = np.stack(
            [
                np.full_like(delta, 1.00),
                np.full_like(delta, 0.50),
                np.full_like(delta, 0.86),
            ],
            axis=-1,
        ).astype(np.float32)
        generated = generated + delta[..., None] * petal_axis * chroma

    return np.ascontiguousarray(generated, dtype=np.float32)


def apply_petal_edge_clarity(original: np.ndarray, restored: np.ndarray, cfg: DeblurConfig) -> np.ndarray:
    amount = float(cfg.petal_edge_clarity_amount)
    if amount <= 0.0:
        return restored

    petal_mask = _petal_texture_mask(original, cfg)
    if not np.any(petal_mask > 1e-4):
        return restored

    luma = _luma(restored).astype(np.float32)
    radius = max(1, int(cfg.petal_edge_clarity_radius))
    low = _box_blur_gray(luma, radius)
    detail = luma - low
    limit = max(0.0, float(cfg.petal_edge_clarity_max_delta))
    if limit > 0.0:
        detail = np.clip(detail, -limit, limit)

    soft_edge = _soft_edge_activity(original, cfg)
    edge_mask = np.clip(
        petal_mask * (0.20 + soft_edge * float(cfg.petal_edge_clarity_soft_edge_weight)),
        0.0,
        1.0,
    )
    delta = detail * amount * edge_mask

    new_luma = np.maximum(luma + delta, 0.0)
    ratio = np.ones_like(luma, dtype=np.float32)
    valid = luma > 1e-6
    ratio[valid] = np.clip(new_luma[valid] / luma[valid], 0.70, 1.35)
    clarified = restored * ratio[..., None]
    if np.any(~valid):
        clarified[~valid] = restored[~valid] + delta[~valid, None]
    return np.ascontiguousarray(clarified, dtype=np.float32)


class DeblurPipeline:
    def __init__(self, config: DeblurConfig | None = None):
        self.config = config or DeblurConfig()

    def _load_model(self, weights: str | Path | None, device: torch.device) -> nn.Module:
        if weights:
            return load_checkpoint(weights, device=device)
        if self.config.classical:
            return ClassicalDeblurModule(amount=self.config.classical_amount).to(device).eval()
        raise ValueError("weights are required unless --classical is set")

    def _restore_reference(
        self,
        model: nn.Module,
        device: torch.device,
        reference_rgb: np.ndarray,
        use_autocast: bool,
        autocast_type: str,
    ) -> np.ndarray:
        tensor = numpy_to_tensor(reference_rgb, device)
        with torch.inference_mode():
            with torch.autocast(device_type=autocast_type, enabled=use_autocast):
                pred = model(tensor)
        return stabilize_prediction(reference_rgb, tensor_to_numpy(pred), self.config)

    def _process_source(self, source: ImageSource, model: nn.Module, device: torch.device) -> tuple[BlurReport, np.ndarray]:
        cfg = self.config
        tile_size = cfg.tile_size or auto_tile_size(device, cfg.gpu_memory_mb, cfg.classical)
        overlap = min(cfg.overlap, max(0, tile_size // 2))
        context = max(0, cfg.context)
        report = detect_blur_from_source(source)
        width, height = source.width, source.height
        tiles = list(iter_tiles(width, height, tile_size, overlap))
        use_autocast = cfg.amp and device.type == "cuda" and not cfg.classical
        autocast_type = "cuda" if device.type == "cuda" else "cpu"
        reference = None
        if cfg.use_reference:
            reference_rgb = decode_transfer(source.read_resized(max_size=cfg.reference_max_size), cfg.input_transfer)
            reference = GlobalReference.build(
                reference_rgb,
                width,
                height,
                lambda image: self._restore_reference(model, device, image, use_autocast, autocast_type),
                correction_strength=cfg.reference_correction_strength,
                strength_mix=cfg.reference_strength_mix,
                fullres_strength_mix=cfg.fullres_strength_mix,
            )
        if cfg.verbose:
            ref_text = "off"
            if reference is not None:
                ref_text = (
                    f"{reference.width}x{reference.height}, "
                    f"strength={reference.global_strength:.2f}, "
                    f"correction={reference.correction_strength:.2f}"
                )
            print(
                f"image={width}x{height} blur_score={report.blur_score:.1f} "
                f"device={device.type} tile={tile_size} overlap={overlap} context={context} "
                f"transfer={cfg.input_transfer}->{cfg.output_transfer} reference={ref_text} tiles={len(tiles)}",
                flush=True,
            )

        with tempfile.TemporaryDirectory(prefix="nagi_deblur_") as tmp:
            acc_path = Path(tmp) / "acc.float32"
            weight_path = Path(tmp) / "weight.float32"
            acc = np.memmap(acc_path, dtype=np.float32, mode="w+", shape=(height, width, 3))
            weight = np.memmap(weight_path, dtype=np.float32, mode="w+", shape=(height, width))
            acc[:] = 0.0
            weight[:] = 0.0

            with torch.inference_mode():
                for index, tile in enumerate(tiles, start=1):
                    input_rgb = decode_transfer(
                        source.read_padded(
                            tile.x0 - context,
                            tile.y0 - context,
                            tile.width + context * 2,
                            tile.height + context * 2,
                        ),
                        cfg.input_transfer,
                    )
                    original_core = input_rgb[context : context + tile.height, context : context + tile.width]
                    tensor = numpy_to_tensor(input_rgb, device)
                    with torch.autocast(device_type=autocast_type, enabled=use_autocast):
                        pred = model(tensor)
                    pred_np = tensor_to_numpy(pred)
                    pred_core = pred_np[context : context + tile.height, context : context + tile.width]

                    if reference is not None:
                        pred_core = reference.guide_tile(original_core, pred_core, tile.x0, tile.y0, tile.x1, tile.y1)
                    pred_core = stabilize_prediction(original_core, pred_core, cfg)
                    pred_core = apply_expression_refinement(
                        original_core,
                        pred_core,
                        cfg,
                        origin=(tile.x0, tile.y0),
                    )

                    win = blend_window(tile, width, height, overlap)
                    acc[tile.y0 : tile.y1, tile.x0 : tile.x1] += pred_core * win[..., None]
                    weight[tile.y0 : tile.y1, tile.x0 : tile.x1] += win

                    if cfg.verbose and (index == 1 or index == len(tiles) or index % 25 == 0):
                        print(f"processed {index}/{len(tiles)} tiles", flush=True)

            acc.flush()
            weight.flush()
            out_path = Path(tmp) / "out.float32"
            out = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(height, width, 3))
            row_chunk = 1024
            for y in range(0, height, row_chunk):
                y1 = min(height, y + row_chunk)
                denom = np.maximum(weight[y:y1, :, None], 1e-6)
                out[y:y1] = acc[y:y1] / denom
            out.flush()
            return report, np.asarray(out).copy()

    def run_array(self, image: np.ndarray, weights: str | Path | None = None) -> np.ndarray:
        cfg = self.config
        device = choose_device(cfg.device, cfg.gpu_memory_mb)
        model = self._load_model(weights, device=device)
        source = ArrayImageSource(image)
        _, output = self._process_source(source, model, device)
        return encode_transfer(output, cfg.output_transfer)

    def run(self, input_path: str | Path, output_path: str | Path, weights: str | Path | None = None) -> BlurReport:
        cfg = self.config
        device = choose_device(cfg.device, cfg.gpu_memory_mb)
        model = self._load_model(weights, device=device)
        with open_image_source(input_path, prefer_vips=cfg.prefer_vips, convert_to_srgb=cfg.convert_to_srgb) as source:
            report, output = self._process_source(source, model, device)
            save_rgb_array(output_path, encode_transfer(output, cfg.output_transfer), quality=cfg.output_quality)

        return report
