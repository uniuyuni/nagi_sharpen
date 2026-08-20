from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from ..color import as_float32_image, decode_transfer
from ..datasets import _apply_synthetic_defocus, find_dpdd_pairs
from ..metrics import psnr
from ..tile_inference import DeblurConfig, DeblurPipeline


def _load_rgb(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _center_crop(image: Image.Image, crop_size: int) -> Image.Image:
    if min(image.size) < crop_size:
        scale = crop_size / min(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)
    x = max(0, (image.width - crop_size) // 2)
    y = max(0, (image.height - crop_size) // 2)
    return image.crop((x, y, x + crop_size, y + crop_size))


def evaluate(args: argparse.Namespace) -> dict[str, float | int]:
    pairs = find_dpdd_pairs(args.data, split=args.split, view=args.dpdd_view)
    if args.max_images > 0:
        pairs = pairs[: args.max_images]

    config = DeblurConfig(
        tile_size=args.tile_size,
        overlap=args.overlap,
        context=args.context,
        device=args.device,
        use_reference=False,
        artifact_safe=args.artifact_safe,
        residual_scale=args.residual_scale,
        max_residual=args.max_residual,
        adaptive_residual_amount=args.adaptive_residual_amount,
        adaptive_residual_radius=args.adaptive_residual_radius,
        adaptive_residual_percentile=args.adaptive_residual_percentile,
        adaptive_residual_max_scale=args.adaptive_residual_max_scale,
        adaptive_blur_weight=args.adaptive_blur_weight,
        adaptive_blur_radius=args.adaptive_blur_radius,
        adaptive_blur_percentile=args.adaptive_blur_percentile,
        defocus_map_amount=args.defocus_map_amount,
        defocus_map_radius=args.defocus_map_radius,
        defocus_map_percentile=args.defocus_map_percentile,
        defocus_map_max_scale=args.defocus_map_max_scale,
        defocus_map_detail_weight=args.defocus_map_detail_weight,
        detail_boost_amount=args.detail_boost_amount,
        detail_boost_radius=args.detail_boost_radius,
        detail_boost_threshold=args.detail_boost_threshold,
        detail_boost_max_residual=args.detail_boost_max_residual,
        detail_boost_residual_weight=args.detail_boost_residual_weight,
        detail_boost_soft_edge_suppression=args.detail_boost_soft_edge_suppression,
        local_contrast_amount=args.local_contrast_amount,
        local_contrast_radius=args.local_contrast_radius,
        local_contrast_max_residual=args.local_contrast_max_residual,
        local_contrast_defocus_weight=args.local_contrast_defocus_weight,
        local_contrast_residual_weight=args.local_contrast_residual_weight,
        soft_edge_refine_amount=args.soft_edge_refine_amount,
        soft_edge_refine_radius=args.soft_edge_refine_radius,
        soft_edge_refine_max_residual=args.soft_edge_refine_max_residual,
        soft_edge_refine_defocus_weight=args.soft_edge_refine_defocus_weight,
        soft_edge_refine_halo_suppression=args.soft_edge_refine_halo_suppression,
        soft_edge_tone_amount=args.soft_edge_tone_amount,
        soft_edge_tone_radius=args.soft_edge_tone_radius,
        soft_edge_tone_max_delta=args.soft_edge_tone_max_delta,
        soft_edge_tone_defocus_weight=args.soft_edge_tone_defocus_weight,
        soft_edge_tone_halo_suppression=args.soft_edge_tone_halo_suppression,
        dark_halo_guard_amount=args.dark_halo_guard_amount,
        dark_halo_guard_max_darken=args.dark_halo_guard_max_darken,
        dark_halo_guard_radius=args.dark_halo_guard_radius,
        dark_halo_guard_defocus_weight=args.dark_halo_guard_defocus_weight,
        petal_texture_amount=args.petal_texture_amount,
        petal_texture_max_delta=args.petal_texture_max_delta,
        petal_texture_spacing=args.petal_texture_spacing,
        petal_texture_angle_deg=args.petal_texture_angle_deg,
        petal_texture_luma_min=args.petal_texture_luma_min,
        petal_texture_pink_threshold=args.petal_texture_pink_threshold,
        petal_texture_mask_blur_radius=args.petal_texture_mask_blur_radius,
        petal_texture_defocus_weight=args.petal_texture_defocus_weight,
        petal_texture_soft_edge_weight=args.petal_texture_soft_edge_weight,
        petal_edge_clarity_amount=args.petal_edge_clarity_amount,
        petal_edge_clarity_radius=args.petal_edge_clarity_radius,
        petal_edge_clarity_max_delta=args.petal_edge_clarity_max_delta,
        petal_edge_clarity_soft_edge_weight=args.petal_edge_clarity_soft_edge_weight,
        input_transfer="linear",
        output_transfer="linear",
        verbose=False,
        prefer_vips=False,
    )
    pipeline = DeblurPipeline(config)
    baseline_scores: list[float] = []
    restored_scores: list[float] = []
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    for pair in pairs:
        sharp_image = _center_crop(_load_rgb(pair.sharp), args.crop_size)
        blurred_image = _apply_synthetic_defocus(
            sharp_image,
            min_radius=args.radius,
            max_radius=args.radius,
            mode=args.mode,
            partial_prob=args.partial_prob,
        )
        sharp = decode_transfer(as_float32_image(np.asarray(sharp_image)), "srgb")
        blurred = decode_transfer(as_float32_image(np.asarray(blurred_image)), "srgb")
        restored = pipeline.run_array(blurred, weights=args.weights)
        baseline_scores.append(psnr(blurred, sharp))
        restored_scores.append(psnr(restored, sharp))

    baseline = np.array(baseline_scores, dtype=np.float64)
    restored = np.array(restored_scores, dtype=np.float64)
    delta = restored - baseline
    return {
        "count": len(pairs),
        "baseline_psnr_mean": float(np.mean(baseline)),
        "restored_psnr_mean": float(np.mean(restored)),
        "delta_psnr_mean": float(np.mean(delta)),
        "delta_psnr_median": float(np.median(delta)),
        "improved_count": int(np.sum(delta > 0.0)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on fixed synthetic defocus crops.")
    parser.add_argument("data", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--dpdd-view", choices=["combined", "left", "right"], default="combined")
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--radius", type=float, default=4.0)
    parser.add_argument("--mode", choices=["gaussian", "disk", "mixed", "realistic"], default="mixed")
    parser.add_argument("--partial-prob", type=float, default=0.65)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--artifact-safe", action="store_true")
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--max-residual", type=float)
    parser.add_argument("--adaptive-residual-amount", type=float, default=0.0)
    parser.add_argument("--adaptive-residual-radius", type=int, default=6)
    parser.add_argument("--adaptive-residual-percentile", type=float, default=92.0)
    parser.add_argument("--adaptive-residual-max-scale", type=float, default=1.35)
    parser.add_argument("--adaptive-blur-weight", type=float, default=0.0)
    parser.add_argument("--adaptive-blur-radius", type=int, default=4)
    parser.add_argument("--adaptive-blur-percentile", type=float, default=90.0)
    parser.add_argument("--defocus-map-amount", type=float, default=0.0)
    parser.add_argument("--defocus-map-radius", type=int, default=7)
    parser.add_argument("--defocus-map-percentile", type=float, default=90.0)
    parser.add_argument("--defocus-map-max-scale", type=float, default=1.20)
    parser.add_argument("--defocus-map-detail-weight", type=float, default=0.0)
    parser.add_argument("--detail-boost-amount", type=float, default=0.0)
    parser.add_argument("--detail-boost-radius", type=int, default=2)
    parser.add_argument("--detail-boost-threshold", type=float, default=0.10)
    parser.add_argument("--detail-boost-max-residual", type=float)
    parser.add_argument("--detail-boost-residual-weight", type=float, default=0.0)
    parser.add_argument("--detail-boost-soft-edge-suppression", type=float, default=0.0)
    parser.add_argument("--local-contrast-amount", type=float, default=0.0)
    parser.add_argument("--local-contrast-radius", type=int, default=8)
    parser.add_argument("--local-contrast-max-residual", type=float)
    parser.add_argument("--local-contrast-defocus-weight", type=float, default=0.0)
    parser.add_argument("--local-contrast-residual-weight", type=float, default=0.0)
    parser.add_argument("--soft-edge-refine-amount", type=float, default=0.0)
    parser.add_argument("--soft-edge-refine-radius", type=int, default=2)
    parser.add_argument("--soft-edge-refine-max-residual", type=float)
    parser.add_argument("--soft-edge-refine-defocus-weight", type=float, default=0.0)
    parser.add_argument("--soft-edge-refine-halo-suppression", type=float, default=0.0)
    parser.add_argument("--soft-edge-tone-amount", type=float, default=0.0)
    parser.add_argument("--soft-edge-tone-radius", type=int, default=3)
    parser.add_argument("--soft-edge-tone-max-delta", type=float)
    parser.add_argument("--soft-edge-tone-defocus-weight", type=float, default=0.0)
    parser.add_argument("--soft-edge-tone-halo-suppression", type=float, default=0.0)
    parser.add_argument("--dark-halo-guard-amount", type=float, default=0.0)
    parser.add_argument("--dark-halo-guard-max-darken", type=float, default=0.02)
    parser.add_argument("--dark-halo-guard-radius", type=int, default=2)
    parser.add_argument("--dark-halo-guard-defocus-weight", type=float, default=0.0)
    parser.add_argument("--petal-texture-amount", type=float, default=0.0)
    parser.add_argument("--petal-texture-max-delta", type=float, default=0.018)
    parser.add_argument("--petal-texture-spacing", type=float, default=11.0)
    parser.add_argument("--petal-texture-angle-deg", type=float, default=-16.0)
    parser.add_argument("--petal-texture-luma-min", type=float, default=0.34)
    parser.add_argument("--petal-texture-pink-threshold", type=float, default=0.035)
    parser.add_argument("--petal-texture-mask-blur-radius", type=int, default=4)
    parser.add_argument("--petal-texture-defocus-weight", type=float, default=0.75)
    parser.add_argument("--petal-texture-soft-edge-weight", type=float, default=0.35)
    parser.add_argument("--petal-edge-clarity-amount", type=float, default=0.0)
    parser.add_argument("--petal-edge-clarity-radius", type=int, default=3)
    parser.add_argument("--petal-edge-clarity-max-delta", type=float, default=0.030)
    parser.add_argument("--petal-edge-clarity-soft-edge-weight", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    summary = evaluate(args)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
