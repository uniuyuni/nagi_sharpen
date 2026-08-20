from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evaluate import evaluate_pairs, summarize
from ..train import validation_selection_score
from .evaluate_synthetic_defocus import evaluate as evaluate_synthetic


def _common_inference_args(args: argparse.Namespace) -> dict[str, object]:
    return {
        "device": args.device,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "context": args.context,
        "residual_scale": args.residual_scale,
        "max_residual": args.max_residual,
        "artifact_safe": args.artifact_safe,
        "adaptive_residual_amount": args.adaptive_residual_amount,
        "adaptive_residual_radius": args.adaptive_residual_radius,
        "adaptive_residual_percentile": args.adaptive_residual_percentile,
        "adaptive_residual_max_scale": args.adaptive_residual_max_scale,
        "adaptive_blur_weight": args.adaptive_blur_weight,
        "adaptive_blur_radius": args.adaptive_blur_radius,
        "adaptive_blur_percentile": args.adaptive_blur_percentile,
        "defocus_map_amount": args.defocus_map_amount,
        "defocus_map_radius": args.defocus_map_radius,
        "defocus_map_percentile": args.defocus_map_percentile,
        "defocus_map_max_scale": args.defocus_map_max_scale,
        "defocus_map_detail_weight": args.defocus_map_detail_weight,
        "detail_boost_amount": args.detail_boost_amount,
        "detail_boost_radius": args.detail_boost_radius,
        "detail_boost_threshold": args.detail_boost_threshold,
        "detail_boost_max_residual": args.detail_boost_max_residual,
        "detail_boost_residual_weight": args.detail_boost_residual_weight,
        "detail_boost_soft_edge_suppression": args.detail_boost_soft_edge_suppression,
        "local_contrast_amount": args.local_contrast_amount,
        "local_contrast_radius": args.local_contrast_radius,
        "local_contrast_max_residual": args.local_contrast_max_residual,
        "local_contrast_defocus_weight": args.local_contrast_defocus_weight,
        "local_contrast_residual_weight": args.local_contrast_residual_weight,
        "soft_edge_refine_amount": args.soft_edge_refine_amount,
        "soft_edge_refine_radius": args.soft_edge_refine_radius,
        "soft_edge_refine_max_residual": args.soft_edge_refine_max_residual,
        "soft_edge_refine_defocus_weight": args.soft_edge_refine_defocus_weight,
        "soft_edge_refine_halo_suppression": args.soft_edge_refine_halo_suppression,
        "soft_edge_tone_amount": args.soft_edge_tone_amount,
        "soft_edge_tone_radius": args.soft_edge_tone_radius,
        "soft_edge_tone_max_delta": args.soft_edge_tone_max_delta,
        "soft_edge_tone_defocus_weight": args.soft_edge_tone_defocus_weight,
        "soft_edge_tone_halo_suppression": args.soft_edge_tone_halo_suppression,
        "dark_halo_guard_amount": args.dark_halo_guard_amount,
        "dark_halo_guard_max_darken": args.dark_halo_guard_max_darken,
        "dark_halo_guard_radius": args.dark_halo_guard_radius,
        "dark_halo_guard_defocus_weight": args.dark_halo_guard_defocus_weight,
        "petal_texture_amount": args.petal_texture_amount,
        "petal_texture_max_delta": args.petal_texture_max_delta,
        "petal_texture_spacing": args.petal_texture_spacing,
        "petal_texture_angle_deg": args.petal_texture_angle_deg,
        "petal_texture_luma_min": args.petal_texture_luma_min,
        "petal_texture_pink_threshold": args.petal_texture_pink_threshold,
        "petal_texture_mask_blur_radius": args.petal_texture_mask_blur_radius,
        "petal_texture_defocus_weight": args.petal_texture_defocus_weight,
        "petal_texture_soft_edge_weight": args.petal_texture_soft_edge_weight,
        "petal_edge_clarity_amount": args.petal_edge_clarity_amount,
        "petal_edge_clarity_radius": args.petal_edge_clarity_radius,
        "petal_edge_clarity_max_delta": args.petal_edge_clarity_max_delta,
        "petal_edge_clarity_soft_edge_weight": args.petal_edge_clarity_soft_edge_weight,
    }


def _synthetic_args(args: argparse.Namespace, weights: Path) -> argparse.Namespace:
    return argparse.Namespace(
        data=args.data,
        weights=weights,
        split=args.split,
        dpdd_view=args.dpdd_view,
        max_images=args.max_images,
        crop_size=args.crop_size,
        radius=args.synthetic_radius,
        mode=args.synthetic_mode,
        partial_prob=args.synthetic_partial_prob,
        seed=args.seed,
        json=None,
        **_common_inference_args(args),
    )


def _paired_args(args: argparse.Namespace, weights: Path) -> argparse.Namespace:
    return argparse.Namespace(
        data=str(args.data),
        dataset=args.dataset,
        subset=args.subset,
        split=args.split,
        mix=None,
        rsblur_source="real",
        dpdd_view=args.dpdd_view,
        pairs_file=None,
        blur_dir=None,
        sharp_dir=None,
        weights=weights,
        classical=False,
        classical_amount=0.65,
        max_images=args.max_images,
        crop_size=args.crop_size,
        seed=args.seed,
        source_transfer=args.source_transfer,
        data_range=1.0,
        gpu_memory_mb=8192,
        no_amp=False,
        no_reference=True,
        reference_max_size=1024,
        reference_correction_strength=0.75,
        reference_strength_mix=0.70,
        fullres_strength_mix=0.75,
        csv=None,
        json=None,
        quiet=True,
        **_common_inference_args(args),
    )


def evaluate_candidate(args: argparse.Namespace, weights: Path) -> dict[str, object]:
    synthetic = evaluate_synthetic(_synthetic_args(args, weights))
    paired = summarize(evaluate_pairs(_paired_args(args, weights)))
    synthetic_delta = float(synthetic["delta_psnr_mean"])
    paired_delta = float(paired["delta_psnr_mean"])
    score = validation_selection_score(
        synthetic_delta,
        paired_delta=paired_delta,
        paired_guard_weight=args.paired_guard_weight,
        paired_guard_min_delta=args.paired_guard_min_delta,
    )
    return {
        "weights": str(weights),
        "score": score,
        "synthetic": synthetic,
        "paired": paired,
    }


def select_checkpoints(args: argparse.Namespace) -> dict[str, object]:
    rows = [evaluate_candidate(args, Path(weights)) for weights in args.weights]
    rows.sort(key=lambda row: float(row["score"]), reverse=True)
    return {"best": rows[0] if rows else None, "candidates": rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select checkpoints using pipeline synthetic + paired validation.")
    parser.add_argument("data", type=Path)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", choices=["dpdd"], default="dpdd")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--subset", choices=["J", "R"], default="J")
    parser.add_argument("--dpdd-view", choices=["combined", "left", "right"], default="combined")
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--source-transfer", choices=["srgb", "linear"], default="srgb")
    parser.add_argument("--synthetic-radius", type=float, default=5.0)
    parser.add_argument("--synthetic-mode", choices=["gaussian", "disk", "mixed", "realistic"], default="realistic")
    parser.add_argument("--synthetic-partial-prob", type=float, default=0.80)
    parser.add_argument("--paired-guard-weight", type=float, default=3.0)
    parser.add_argument("--paired-guard-min-delta", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--artifact-safe", action="store_true")
    parser.add_argument("--residual-scale", type=float, default=0.98)
    parser.add_argument("--max-residual", type=float, default=0.16)
    parser.add_argument("--adaptive-residual-amount", type=float, default=0.07)
    parser.add_argument("--adaptive-residual-radius", type=int, default=6)
    parser.add_argument("--adaptive-residual-percentile", type=float, default=94.0)
    parser.add_argument("--adaptive-residual-max-scale", type=float, default=1.09)
    parser.add_argument("--adaptive-blur-weight", type=float, default=0.16)
    parser.add_argument("--adaptive-blur-radius", type=int, default=5)
    parser.add_argument("--adaptive-blur-percentile", type=float, default=90.0)
    parser.add_argument("--defocus-map-amount", type=float, default=0.08)
    parser.add_argument("--defocus-map-radius", type=int, default=8)
    parser.add_argument("--defocus-map-percentile", type=float, default=90.0)
    parser.add_argument("--defocus-map-max-scale", type=float, default=1.07)
    parser.add_argument("--defocus-map-detail-weight", type=float, default=0.12)
    parser.add_argument("--detail-boost-amount", type=float, default=0.18)
    parser.add_argument("--detail-boost-radius", type=int, default=2)
    parser.add_argument("--detail-boost-threshold", type=float, default=0.09)
    parser.add_argument("--detail-boost-max-residual", type=float, default=0.065)
    parser.add_argument("--detail-boost-residual-weight", type=float, default=0.16)
    parser.add_argument("--detail-boost-soft-edge-suppression", type=float, default=0.85)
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
    parser.add_argument("--soft-edge-tone-amount", type=float, default=0.04)
    parser.add_argument("--soft-edge-tone-radius", type=int, default=3)
    parser.add_argument("--soft-edge-tone-max-delta", type=float, default=0.026)
    parser.add_argument("--soft-edge-tone-defocus-weight", type=float, default=0.35)
    parser.add_argument("--soft-edge-tone-halo-suppression", type=float, default=0.95)
    parser.add_argument("--dark-halo-guard-amount", type=float, default=0.15)
    parser.add_argument("--dark-halo-guard-max-darken", type=float, default=0.006)
    parser.add_argument("--dark-halo-guard-radius", type=int, default=3)
    parser.add_argument("--dark-halo-guard-defocus-weight", type=float, default=0.45)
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
    result = select_checkpoints(args)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
