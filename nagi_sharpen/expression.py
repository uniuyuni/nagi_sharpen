from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from .tile_inference import DeblurConfig


@dataclass(frozen=True)
class ExpressionConfig:
    detail_boost_amount: float = 0.0
    local_contrast_amount: float = 0.0
    soft_edge_refine_amount: float = 0.0
    soft_edge_tone_amount: float = 0.0
    dark_halo_guard_amount: float = 0.0
    petal_edge_clarity_amount: float = 0.0
    petal_texture_amount: float = 0.0
    petal_detail_amount: float = 0.0
    expression_detail_amount: float = 0.0

    @classmethod
    def from_deblur_config(cls, cfg: DeblurConfig) -> ExpressionConfig:
        return cls(
            detail_boost_amount=float(cfg.detail_boost_amount),
            local_contrast_amount=float(cfg.local_contrast_amount),
            soft_edge_refine_amount=float(cfg.soft_edge_refine_amount),
            soft_edge_tone_amount=float(cfg.soft_edge_tone_amount),
            dark_halo_guard_amount=float(cfg.dark_halo_guard_amount),
            petal_edge_clarity_amount=float(cfg.petal_edge_clarity_amount),
            petal_texture_amount=float(cfg.petal_texture_amount),
            petal_detail_amount=float(cfg.petal_detail_amount),
            expression_detail_amount=float(cfg.expression_detail_amount),
        )

    @property
    def has_any_effect(self) -> bool:
        return any(
            value > 0.0
            for value in (
                self.detail_boost_amount,
                self.local_contrast_amount,
                self.soft_edge_refine_amount,
                self.soft_edge_tone_amount,
                self.dark_halo_guard_amount,
                self.petal_edge_clarity_amount,
                self.petal_texture_amount,
                self.petal_detail_amount,
                self.expression_detail_amount,
            )
        )


@dataclass(frozen=True)
class ExpressionMaps:
    defocus: np.ndarray | None = None
    soft_edge: np.ndarray | None = None
    petal: np.ndarray | None = None


def apply_expression_refinement(
    original: np.ndarray,
    restored: np.ndarray,
    cfg: DeblurConfig,
    *,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    # Imported lazily to keep the expression module decoupled from the lower-level
    # image-processing implementation details in tile_inference.
    from .tile_inference import (
        _box_blur_gray,
        _coordinate_value_noise,
        _defocus_activity,
        _edge_strength,
        _luma,
        _soft_edge_activity,
        _petal_texture_mask,
        apply_dark_halo_guard,
        apply_detail_boost,
        apply_local_contrast_boost,
        apply_petal_detail_generation,
        apply_petal_edge_clarity,
        apply_petal_texture_synthesis,
        apply_soft_edge_refine,
        apply_soft_edge_tone_refine,
    )

    def apply_expression_delta_prototype(
        original_local: np.ndarray,
        restored_local: np.ndarray,
        local_cfg: DeblurConfig,
        local_origin: tuple[int, int],
    ) -> np.ndarray:
        amount = float(local_cfg.expression_detail_amount)
        if amount <= 0.0:
            return restored_local

        petal = _petal_texture_mask(original_local, local_cfg)
        defocus = _defocus_activity(original_local, local_cfg)
        soft_edge = _soft_edge_activity(original_local, local_cfg)
        petal_floor = float(np.clip(local_cfg.expression_detail_petal_floor, 0.0, 1.0))
        confidence = petal * float(local_cfg.expression_detail_petal_weight)
        confidence = np.maximum(
            confidence,
            defocus * float(local_cfg.expression_detail_defocus_weight) * np.maximum(petal, petal_floor),
        )
        confidence = np.maximum(
            confidence,
            soft_edge * float(local_cfg.expression_detail_soft_edge_weight) * np.maximum(petal, petal_floor),
        )
        neutral_suppression = float(np.clip(local_cfg.expression_detail_neutral_suppression, 0.0, 1.0))
        if neutral_suppression > 0.0:
            confidence *= 1.0 - neutral_suppression * np.clip(1.0 - petal, 0.0, 1.0)
        confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32)
        if not np.any(confidence > 1e-4):
            return restored_local

        restored_luma = _luma(restored_local).astype(np.float32)
        height, width = confidence.shape
        y0, x0 = int(local_origin[1]), int(local_origin[0])
        yy, xx = np.mgrid[y0 : y0 + height, x0 : x0 + width].astype(np.float32)
        coarse_scale = max(4.0, float(local_cfg.expression_detail_scale))
        fine_scale = max(3.0, float(local_cfg.expression_detail_fine_scale))

        coarse = _coordinate_value_noise(xx, yy, coarse_scale * 1.9, 411.0)
        mid = _coordinate_value_noise(xx, yy, coarse_scale, 587.0)
        fine = _coordinate_value_noise(xx, yy, fine_scale, 773.0)
        texture = coarse * 0.52 + mid * 0.33 + fine * 0.15
        texture = np.tanh(texture * 1.35).astype(np.float32)
        texture = texture - _box_blur_gray(texture, 2)
        texture = np.clip(texture, -0.85, 0.85).astype(np.float32)

        edge_gate = 1.0 - np.clip(
            _edge_strength(_luma(original_local)) * float(local_cfg.expression_detail_edge_suppression),
            0.0,
            0.92,
        )
        highlight_gate = np.clip((1.30 - restored_luma) / 0.55, 0.20, 1.0)
        delta = (
            texture
            * amount
            * float(local_cfg.expression_detail_max_delta)
            * np.clip(confidence * edge_gate * highlight_gate, 0.0, 1.0)
        ).astype(np.float32)

        new_luma = np.maximum(restored_luma + delta, 0.0)
        ratio = np.ones_like(restored_luma, dtype=np.float32)
        valid = restored_luma > 1e-6
        ratio[valid] = np.clip(new_luma[valid] / restored_luma[valid], 0.72, 1.34)
        generated = restored_local * ratio[..., None]
        if np.any(~valid):
            generated[~valid] = restored_local[~valid] + delta[~valid, None]

        chroma = float(local_cfg.expression_detail_chroma_mix)
        if chroma > 0.0:
            petal_axis = np.stack(
                [
                    np.full_like(delta, 1.00),
                    np.full_like(delta, 0.54),
                    np.full_like(delta, 0.84),
                ],
                axis=-1,
            ).astype(np.float32)
            generated = generated + delta[..., None] * petal_axis * chroma
        return np.ascontiguousarray(generated, dtype=np.float32)

    refined = restored
    refined = apply_detail_boost(original, refined, cfg)
    refined = apply_local_contrast_boost(original, refined, cfg)
    refined = apply_soft_edge_refine(original, refined, cfg)
    refined = apply_soft_edge_tone_refine(original, refined, cfg)
    refined = apply_dark_halo_guard(original, refined, cfg)
    refined = apply_petal_edge_clarity(original, refined, cfg)
    refined = apply_expression_delta_prototype(original, refined, cfg, origin)
    refined = apply_petal_detail_generation(original, refined, cfg, origin=origin)
    refined = apply_petal_texture_synthesis(original, refined, cfg, origin=origin)
    return np.ascontiguousarray(refined, dtype=np.float32)


def build_expression_inputs(
    original: torch.Tensor,
    restored: torch.Tensor,
    maps: ExpressionMaps | None = None,
) -> torch.Tensor:
    residual = restored - original
    features = [original, restored, residual]
    if maps is None:
        zeros = torch.zeros_like(original[:, :1])
        features.extend([zeros, zeros, zeros])
    else:
        for maybe_map in (maps.defocus, maps.soft_edge, maps.petal):
            if maybe_map is None:
                features.append(torch.zeros_like(original[:, :1]))
                continue
            map_tensor = torch.from_numpy(np.ascontiguousarray(maybe_map)).to(
                device=original.device,
                dtype=original.dtype,
            )
            if map_tensor.ndim == 2:
                map_tensor = map_tensor.unsqueeze(0).unsqueeze(0)
            elif map_tensor.ndim == 3:
                map_tensor = map_tensor.unsqueeze(1)
            features.append(map_tensor)
    return torch.cat(features, dim=1)


class ExpressionRefinementHead(nn.Module):
    def __init__(self, in_channels: int = 12, hidden_channels: int = 24, blocks: int = 4):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        ]
        for _ in range(max(1, blocks)):
            layers.extend(
                [
                    nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                    nn.GELU(),
                ]
            )
        self.backbone = nn.Sequential(*layers)
        self.delta_head = nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1)
        self.confidence_head = nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        delta = self.delta_head(features)
        confidence = torch.sigmoid(self.confidence_head(features))
        return delta, confidence


__all__ = [
    "ExpressionConfig",
    "ExpressionMaps",
    "ExpressionRefinementHead",
    "apply_expression_refinement",
    "build_expression_inputs",
]
