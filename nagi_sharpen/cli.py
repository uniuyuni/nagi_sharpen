from __future__ import annotations

import argparse
import json
from pathlib import Path

from .blur_detection import detect_blur
from .evaluate import add_evaluate_arguments, evaluate_pairs, summarize, write_outputs
from .inspect import add_inspect_arguments, inspect_image, write_previews, write_report
from .presets import load_preset
from .tile_inference import DeblurConfig, DeblurPipeline
from .train import add_train_arguments, train_from_args


def _choose_arg(args: argparse.Namespace, name: str, preset_value):
    value = getattr(args, name)
    return preset_value if value is None else value


def detect_main(args: argparse.Namespace) -> None:
    report = detect_blur(args.input, sample_max_size=args.sample_max_size)
    payload = {
        "width": report.width,
        "height": report.height,
        "blur_score": round(report.blur_score, 3),
        "is_blurry": report.is_blurry,
        "laplacian_variance": report.laplacian_variance,
        "tenengrad": report.tenengrad,
        "high_frequency_ratio": report.high_frequency_ratio,
        "anisotropy": report.anisotropy,
        "estimated_motion_angle_deg": report.estimated_motion_angle_deg,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def deblur_main(args: argparse.Namespace) -> None:
    preset_config = DeblurConfig()
    preset_weights = None
    if args.preset:
        preset_config, preset_weights = load_preset(args.preset)

    config = DeblurConfig(
        tile_size=_choose_arg(args, "tile_size", preset_config.tile_size),
        overlap=_choose_arg(args, "overlap", preset_config.overlap),
        context=_choose_arg(args, "context", preset_config.context),
        device=_choose_arg(args, "device", preset_config.device),
        gpu_memory_mb=_choose_arg(args, "gpu_memory_mb", preset_config.gpu_memory_mb),
        amp=preset_config.amp if args.no_amp is None else not args.no_amp,
        classical=preset_config.classical if args.classical is None else args.classical,
        classical_amount=_choose_arg(args, "classical_amount", preset_config.classical_amount),
        use_reference=preset_config.use_reference if args.no_reference is None else not args.no_reference,
        reference_max_size=_choose_arg(args, "reference_max_size", preset_config.reference_max_size),
        reference_correction_strength=_choose_arg(
            args,
            "reference_correction_strength",
            preset_config.reference_correction_strength,
        ),
        reference_strength_mix=_choose_arg(args, "reference_strength_mix", preset_config.reference_strength_mix),
        fullres_strength_mix=_choose_arg(args, "fullres_strength_mix", preset_config.fullres_strength_mix),
        residual_scale=_choose_arg(args, "residual_scale", preset_config.residual_scale),
        max_residual=_choose_arg(args, "max_residual", preset_config.max_residual),
        artifact_safe=preset_config.artifact_safe if args.artifact_safe is None else args.artifact_safe,
        input_transfer=_choose_arg(args, "input_transfer", preset_config.input_transfer),
        output_transfer=_choose_arg(args, "output_transfer", preset_config.output_transfer),
        convert_to_srgb=preset_config.convert_to_srgb
        if args.preserve_file_color_space is None
        else not args.preserve_file_color_space,
        output_quality=_choose_arg(args, "quality", preset_config.output_quality),
        prefer_vips=preset_config.prefer_vips if args.no_vips is None else not args.no_vips,
        verbose=preset_config.verbose if args.quiet is None else not args.quiet,
        artifact_edge_suppression=preset_config.artifact_edge_suppression,
        artifact_highlight_threshold=preset_config.artifact_highlight_threshold,
        artifact_highlight_suppression=preset_config.artifact_highlight_suppression,
        adaptive_residual_amount=_choose_arg(args, "adaptive_residual_amount", preset_config.adaptive_residual_amount),
        adaptive_residual_radius=_choose_arg(args, "adaptive_residual_radius", preset_config.adaptive_residual_radius),
        adaptive_residual_percentile=_choose_arg(
            args,
            "adaptive_residual_percentile",
            preset_config.adaptive_residual_percentile,
        ),
        adaptive_residual_max_scale=_choose_arg(
            args,
            "adaptive_residual_max_scale",
            preset_config.adaptive_residual_max_scale,
        ),
        adaptive_blur_weight=_choose_arg(args, "adaptive_blur_weight", preset_config.adaptive_blur_weight),
        adaptive_blur_radius=_choose_arg(args, "adaptive_blur_radius", preset_config.adaptive_blur_radius),
        adaptive_blur_percentile=_choose_arg(
            args,
            "adaptive_blur_percentile",
            preset_config.adaptive_blur_percentile,
        ),
        defocus_map_amount=_choose_arg(args, "defocus_map_amount", preset_config.defocus_map_amount),
        defocus_map_radius=_choose_arg(args, "defocus_map_radius", preset_config.defocus_map_radius),
        defocus_map_percentile=_choose_arg(args, "defocus_map_percentile", preset_config.defocus_map_percentile),
        defocus_map_max_scale=_choose_arg(args, "defocus_map_max_scale", preset_config.defocus_map_max_scale),
        defocus_map_detail_weight=_choose_arg(
            args,
            "defocus_map_detail_weight",
            preset_config.defocus_map_detail_weight,
        ),
        detail_boost_amount=_choose_arg(args, "detail_boost_amount", preset_config.detail_boost_amount),
        detail_boost_radius=_choose_arg(args, "detail_boost_radius", preset_config.detail_boost_radius),
        detail_boost_threshold=_choose_arg(args, "detail_boost_threshold", preset_config.detail_boost_threshold),
        detail_boost_max_residual=_choose_arg(
            args,
            "detail_boost_max_residual",
            preset_config.detail_boost_max_residual,
        ),
        detail_boost_residual_weight=_choose_arg(
            args,
            "detail_boost_residual_weight",
            preset_config.detail_boost_residual_weight,
        ),
        detail_boost_soft_edge_suppression=_choose_arg(
            args,
            "detail_boost_soft_edge_suppression",
            preset_config.detail_boost_soft_edge_suppression,
        ),
        local_contrast_amount=_choose_arg(args, "local_contrast_amount", preset_config.local_contrast_amount),
        local_contrast_radius=_choose_arg(args, "local_contrast_radius", preset_config.local_contrast_radius),
        local_contrast_max_residual=_choose_arg(
            args,
            "local_contrast_max_residual",
            preset_config.local_contrast_max_residual,
        ),
        local_contrast_defocus_weight=_choose_arg(
            args,
            "local_contrast_defocus_weight",
            preset_config.local_contrast_defocus_weight,
        ),
        local_contrast_residual_weight=_choose_arg(
            args,
            "local_contrast_residual_weight",
            preset_config.local_contrast_residual_weight,
        ),
        soft_edge_refine_amount=_choose_arg(
            args,
            "soft_edge_refine_amount",
            preset_config.soft_edge_refine_amount,
        ),
        soft_edge_refine_radius=_choose_arg(
            args,
            "soft_edge_refine_radius",
            preset_config.soft_edge_refine_radius,
        ),
        soft_edge_refine_max_residual=_choose_arg(
            args,
            "soft_edge_refine_max_residual",
            preset_config.soft_edge_refine_max_residual,
        ),
        soft_edge_refine_defocus_weight=_choose_arg(
            args,
            "soft_edge_refine_defocus_weight",
            preset_config.soft_edge_refine_defocus_weight,
        ),
        soft_edge_refine_halo_suppression=_choose_arg(
            args,
            "soft_edge_refine_halo_suppression",
            preset_config.soft_edge_refine_halo_suppression,
        ),
        soft_edge_tone_amount=_choose_arg(args, "soft_edge_tone_amount", preset_config.soft_edge_tone_amount),
        soft_edge_tone_radius=_choose_arg(args, "soft_edge_tone_radius", preset_config.soft_edge_tone_radius),
        soft_edge_tone_max_delta=_choose_arg(
            args,
            "soft_edge_tone_max_delta",
            preset_config.soft_edge_tone_max_delta,
        ),
        soft_edge_tone_defocus_weight=_choose_arg(
            args,
            "soft_edge_tone_defocus_weight",
            preset_config.soft_edge_tone_defocus_weight,
        ),
        soft_edge_tone_halo_suppression=_choose_arg(
            args,
            "soft_edge_tone_halo_suppression",
            preset_config.soft_edge_tone_halo_suppression,
        ),
        dark_halo_guard_amount=_choose_arg(args, "dark_halo_guard_amount", preset_config.dark_halo_guard_amount),
        dark_halo_guard_max_darken=_choose_arg(
            args,
            "dark_halo_guard_max_darken",
            preset_config.dark_halo_guard_max_darken,
        ),
        dark_halo_guard_radius=_choose_arg(args, "dark_halo_guard_radius", preset_config.dark_halo_guard_radius),
        dark_halo_guard_defocus_weight=_choose_arg(
            args,
            "dark_halo_guard_defocus_weight",
            preset_config.dark_halo_guard_defocus_weight,
        ),
        petal_texture_amount=_choose_arg(args, "petal_texture_amount", preset_config.petal_texture_amount),
        petal_texture_max_delta=_choose_arg(args, "petal_texture_max_delta", preset_config.petal_texture_max_delta),
        petal_texture_spacing=_choose_arg(args, "petal_texture_spacing", preset_config.petal_texture_spacing),
        petal_texture_angle_deg=_choose_arg(args, "petal_texture_angle_deg", preset_config.petal_texture_angle_deg),
        petal_texture_luma_min=_choose_arg(args, "petal_texture_luma_min", preset_config.petal_texture_luma_min),
        petal_texture_pink_threshold=_choose_arg(
            args,
            "petal_texture_pink_threshold",
            preset_config.petal_texture_pink_threshold,
        ),
        petal_texture_mask_blur_radius=_choose_arg(
            args,
            "petal_texture_mask_blur_radius",
            preset_config.petal_texture_mask_blur_radius,
        ),
        petal_texture_defocus_weight=_choose_arg(
            args,
            "petal_texture_defocus_weight",
            preset_config.petal_texture_defocus_weight,
        ),
        petal_texture_soft_edge_weight=_choose_arg(
            args,
            "petal_texture_soft_edge_weight",
            preset_config.petal_texture_soft_edge_weight,
        ),
        petal_edge_clarity_amount=_choose_arg(
            args,
            "petal_edge_clarity_amount",
            preset_config.petal_edge_clarity_amount,
        ),
        petal_edge_clarity_radius=_choose_arg(
            args,
            "petal_edge_clarity_radius",
            preset_config.petal_edge_clarity_radius,
        ),
        petal_edge_clarity_max_delta=_choose_arg(
            args,
            "petal_edge_clarity_max_delta",
            preset_config.petal_edge_clarity_max_delta,
        ),
        petal_edge_clarity_soft_edge_weight=_choose_arg(
            args,
            "petal_edge_clarity_soft_edge_weight",
            preset_config.petal_edge_clarity_soft_edge_weight,
        ),
        petal_detail_amount=_choose_arg(args, "petal_detail_amount", preset_config.petal_detail_amount),
        petal_detail_max_delta=_choose_arg(
            args,
            "petal_detail_max_delta",
            preset_config.petal_detail_max_delta,
        ),
        petal_detail_scale=_choose_arg(args, "petal_detail_scale", preset_config.petal_detail_scale),
        petal_detail_fine_scale=_choose_arg(
            args,
            "petal_detail_fine_scale",
            preset_config.petal_detail_fine_scale,
        ),
        petal_detail_edge_suppression=_choose_arg(
            args,
            "petal_detail_edge_suppression",
            preset_config.petal_detail_edge_suppression,
        ),
        petal_detail_luma_mix=_choose_arg(args, "petal_detail_luma_mix", preset_config.petal_detail_luma_mix),
        petal_detail_chroma_mix=_choose_arg(
            args,
            "petal_detail_chroma_mix",
            preset_config.petal_detail_chroma_mix,
        ),
        expression_detail_amount=_choose_arg(
            args,
            "expression_detail_amount",
            preset_config.expression_detail_amount,
        ),
        expression_detail_max_delta=_choose_arg(
            args,
            "expression_detail_max_delta",
            preset_config.expression_detail_max_delta,
        ),
        expression_detail_scale=_choose_arg(
            args,
            "expression_detail_scale",
            preset_config.expression_detail_scale,
        ),
        expression_detail_fine_scale=_choose_arg(
            args,
            "expression_detail_fine_scale",
            preset_config.expression_detail_fine_scale,
        ),
        expression_detail_chroma_mix=_choose_arg(
            args,
            "expression_detail_chroma_mix",
            preset_config.expression_detail_chroma_mix,
        ),
        expression_detail_petal_weight=_choose_arg(
            args,
            "expression_detail_petal_weight",
            preset_config.expression_detail_petal_weight,
        ),
        expression_detail_defocus_weight=_choose_arg(
            args,
            "expression_detail_defocus_weight",
            preset_config.expression_detail_defocus_weight,
        ),
        expression_detail_soft_edge_weight=_choose_arg(
            args,
            "expression_detail_soft_edge_weight",
            preset_config.expression_detail_soft_edge_weight,
        ),
        expression_detail_edge_suppression=_choose_arg(
            args,
            "expression_detail_edge_suppression",
            preset_config.expression_detail_edge_suppression,
        ),
        expression_detail_petal_floor=_choose_arg(
            args,
            "expression_detail_petal_floor",
            preset_config.expression_detail_petal_floor,
        ),
        expression_detail_neutral_suppression=_choose_arg(
            args,
            "expression_detail_neutral_suppression",
            preset_config.expression_detail_neutral_suppression,
        ),
    )
    pipeline = DeblurPipeline(config)
    pipeline.run(args.input, args.output, weights=args.weights or preset_weights)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Memory-bounded tiled defocus restoration.")
    sub = parser.add_subparsers(dest="command", required=True)

    detect = sub.add_parser("detect", help="Detect blur in a photo.")
    detect.add_argument("input")
    detect.add_argument("--sample-max-size", type=int, default=2048)
    detect.set_defaults(func=detect_main)

    deblur = sub.add_parser("deblur", help="Restore soft-focus / defocus blur with tiled PyTorch inference.")
    deblur.add_argument("input")
    deblur.add_argument("output")
    deblur.add_argument(
        "--preset",
        help=(
            "Preset name or JSON path. Recommended natural presets are stage15 "
            "and stage15-petal-natural. Strong/experimental presets remain available "
            "for visual review."
        ),
    )
    deblur.add_argument("--weights", type=Path)
    deblur.add_argument("--classical", action=argparse.BooleanOptionalAction, default=None, help="Use deterministic PyTorch fallback without trained weights.")
    deblur.add_argument("--classical-amount", type=float)
    deblur.add_argument("--tile-size", type=int)
    deblur.add_argument("--overlap", type=int)
    deblur.add_argument("--context", type=int)
    deblur.add_argument("--device")
    deblur.add_argument("--gpu-memory-mb", type=int)
    deblur.add_argument("--quality", type=int)
    deblur.add_argument("--no-amp", action="store_true", default=None)
    deblur.add_argument("--no-reference", action="store_true", default=None, help="Disable the downsampled whole-image reference guide.")
    deblur.add_argument("--reference-max-size", type=int)
    deblur.add_argument("--reference-correction-strength", type=float)
    deblur.add_argument("--reference-strength-mix", type=float)
    deblur.add_argument("--fullres-strength-mix", type=float)
    deblur.add_argument("--residual-scale", type=float)
    deblur.add_argument("--max-residual", type=float)
    deblur.add_argument("--artifact-safe", action=argparse.BooleanOptionalAction, default=None)
    deblur.add_argument("--adaptive-residual-amount", type=float)
    deblur.add_argument("--adaptive-residual-radius", type=int)
    deblur.add_argument("--adaptive-residual-percentile", type=float)
    deblur.add_argument("--adaptive-residual-max-scale", type=float)
    deblur.add_argument("--adaptive-blur-weight", type=float)
    deblur.add_argument("--adaptive-blur-radius", type=int)
    deblur.add_argument("--adaptive-blur-percentile", type=float)
    deblur.add_argument("--defocus-map-amount", type=float)
    deblur.add_argument("--defocus-map-radius", type=int)
    deblur.add_argument("--defocus-map-percentile", type=float)
    deblur.add_argument("--defocus-map-max-scale", type=float)
    deblur.add_argument("--defocus-map-detail-weight", type=float)
    deblur.add_argument("--detail-boost-amount", type=float)
    deblur.add_argument("--detail-boost-radius", type=int)
    deblur.add_argument("--detail-boost-threshold", type=float)
    deblur.add_argument("--detail-boost-max-residual", type=float)
    deblur.add_argument("--detail-boost-residual-weight", type=float)
    deblur.add_argument("--detail-boost-soft-edge-suppression", type=float)
    deblur.add_argument("--local-contrast-amount", type=float)
    deblur.add_argument("--local-contrast-radius", type=int)
    deblur.add_argument("--local-contrast-max-residual", type=float)
    deblur.add_argument("--local-contrast-defocus-weight", type=float)
    deblur.add_argument("--local-contrast-residual-weight", type=float)
    deblur.add_argument("--soft-edge-refine-amount", type=float)
    deblur.add_argument("--soft-edge-refine-radius", type=int)
    deblur.add_argument("--soft-edge-refine-max-residual", type=float)
    deblur.add_argument("--soft-edge-refine-defocus-weight", type=float)
    deblur.add_argument("--soft-edge-refine-halo-suppression", type=float)
    deblur.add_argument("--soft-edge-tone-amount", type=float)
    deblur.add_argument("--soft-edge-tone-radius", type=int)
    deblur.add_argument("--soft-edge-tone-max-delta", type=float)
    deblur.add_argument("--soft-edge-tone-defocus-weight", type=float)
    deblur.add_argument("--soft-edge-tone-halo-suppression", type=float)
    deblur.add_argument("--dark-halo-guard-amount", type=float)
    deblur.add_argument("--dark-halo-guard-max-darken", type=float)
    deblur.add_argument("--dark-halo-guard-radius", type=int)
    deblur.add_argument("--dark-halo-guard-defocus-weight", type=float)
    deblur.add_argument("--petal-texture-amount", type=float)
    deblur.add_argument("--petal-texture-max-delta", type=float)
    deblur.add_argument("--petal-texture-spacing", type=float)
    deblur.add_argument("--petal-texture-angle-deg", type=float)
    deblur.add_argument("--petal-texture-luma-min", type=float)
    deblur.add_argument("--petal-texture-pink-threshold", type=float)
    deblur.add_argument("--petal-texture-mask-blur-radius", type=int)
    deblur.add_argument("--petal-texture-defocus-weight", type=float)
    deblur.add_argument("--petal-texture-soft-edge-weight", type=float)
    deblur.add_argument("--petal-edge-clarity-amount", type=float)
    deblur.add_argument("--petal-edge-clarity-radius", type=int)
    deblur.add_argument("--petal-edge-clarity-max-delta", type=float)
    deblur.add_argument("--petal-edge-clarity-soft-edge-weight", type=float)
    deblur.add_argument("--petal-detail-amount", type=float)
    deblur.add_argument("--petal-detail-max-delta", type=float)
    deblur.add_argument("--petal-detail-scale", type=float)
    deblur.add_argument("--petal-detail-fine-scale", type=float)
    deblur.add_argument("--petal-detail-edge-suppression", type=float)
    deblur.add_argument("--petal-detail-luma-mix", type=float)
    deblur.add_argument("--petal-detail-chroma-mix", type=float)
    deblur.add_argument("--expression-detail-amount", type=float)
    deblur.add_argument("--expression-detail-max-delta", type=float)
    deblur.add_argument("--expression-detail-scale", type=float)
    deblur.add_argument("--expression-detail-fine-scale", type=float)
    deblur.add_argument("--expression-detail-chroma-mix", type=float)
    deblur.add_argument("--expression-detail-petal-weight", type=float)
    deblur.add_argument("--expression-detail-defocus-weight", type=float)
    deblur.add_argument("--expression-detail-soft-edge-weight", type=float)
    deblur.add_argument("--expression-detail-edge-suppression", type=float)
    deblur.add_argument("--expression-detail-petal-floor", type=float)
    deblur.add_argument("--expression-detail-neutral-suppression", type=float)
    deblur.add_argument("--input-transfer", choices=["srgb", "linear"])
    deblur.add_argument("--output-transfer", choices=["srgb", "linear"])
    deblur.add_argument(
        "--preserve-file-color-space",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Do not ask pyvips to convert file inputs to sRGB before transfer decoding.",
    )
    deblur.add_argument("--no-vips", action="store_true", default=None)
    deblur.add_argument("--quiet", action="store_true", default=None)
    deblur.set_defaults(func=deblur_main)

    train = sub.add_parser("train", help="Train a defocus restoration model from synthetic or paired data.")
    add_train_arguments(train)
    train.set_defaults(func=train_from_args)

    evaluate = sub.add_parser("evaluate", help="Evaluate PSNR on RealBlur or custom paired data.")
    add_evaluate_arguments(evaluate)
    evaluate.set_defaults(func=evaluate_from_args)

    inspect = sub.add_parser("inspect", help="Inspect a large image without ground truth.")
    add_inspect_arguments(inspect)
    inspect.set_defaults(func=inspect_from_args)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


def evaluate_from_args(args: argparse.Namespace) -> None:
    rows = evaluate_pairs(args)
    summary = summarize(rows)
    write_outputs(rows, args, summary)
    print(json.dumps(summary, indent=2), flush=True)


def inspect_from_args(args: argparse.Namespace) -> None:
    report, rows = inspect_image(args)
    write_report(args, report, rows)
    from .inspect import write_tile_map

    write_tile_map(args, rows)
    write_previews(args, rows)
    print(
        json.dumps(
            {
                "width": report.width,
                "height": report.height,
                "global_blur_score": report.blur_score,
                "top_tile_blur_score": rows[0].blur_score if rows else None,
                "top_tile_motion_score": rows[0].motion_score if rows else None,
                "output_dir": str(args.output_dir),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
