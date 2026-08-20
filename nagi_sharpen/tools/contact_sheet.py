from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..color import as_float32_image, linear_to_srgb, srgb_to_linear
from ..presets import DEFAULT_CHECKPOINT, DPDD_GUARD_CHECKPOINT, load_preset
from ..tile_inference import DeblurConfig, DeblurPipeline


def _load_display_source(path: Path, max_side: int | None = None) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return as_float32_image(np.asarray(image))


def _crop_positions(width: int, height: int, crop_size: int) -> list[tuple[str, int, int]]:
    crop_w = min(crop_size, width)
    crop_h = min(crop_size, height)
    xs = [0, max(0, (width - crop_w) // 2), max(0, width - crop_w)]
    ys = [0, max(0, (height - crop_h) // 2), max(0, height - crop_h)]
    candidates = [
        ("top-left", xs[0], ys[0]),
        ("center", xs[1], ys[1]),
        ("bottom-right", xs[2], ys[2]),
        ("upper-third", xs[1], ys[0]),
        ("lower-third", xs[1], ys[2]),
    ]
    seen: set[tuple[int, int]] = set()
    unique: list[tuple[str, int, int]] = []
    for label, x, y in candidates:
        key = (x, y)
        if key not in seen:
            unique.append((label, x, y))
            seen.add(key)
    return unique


def _content_crop_positions(image_linear: np.ndarray, crop_size: int, max_crops: int) -> list[tuple[str, int, int]]:
    height, width = image_linear.shape[:2]
    crop_w = min(crop_size, width)
    crop_h = min(crop_size, height)
    step = max(64, crop_size // 2)
    xs = list(range(0, max(1, width - crop_w + 1), step))
    ys = list(range(0, max(1, height - crop_h + 1), step))
    if not xs or xs[-1] != width - crop_w:
        xs.append(max(0, width - crop_w))
    if not ys or ys[-1] != height - crop_h:
        ys.append(max(0, height - crop_h))

    luma = image_linear[..., 0] * 0.2126 + image_linear[..., 1] * 0.7152 + image_linear[..., 2] * 0.0722
    scored: list[tuple[float, int, int]] = []
    for y in ys:
        for x in xs:
            crop = luma[y : y + crop_h, x : x + crop_w]
            gy, gx = np.gradient(crop.astype(np.float32))
            edge = np.sqrt(gx * gx + gy * gy)
            texture = float(np.percentile(edge, 90))
            contrast = float(np.std(crop))
            highlight_penalty = float(np.mean(crop > 0.96)) * 0.35
            shadow_penalty = float(np.mean(crop < 0.02)) * 0.15
            score = texture * 0.70 + contrast * 0.30 - highlight_penalty - shadow_penalty
            scored.append((score, x, y))

    selected: list[tuple[str, int, int]] = []
    min_distance = max(1, crop_size // 2)
    for score, x, y in sorted(scored, reverse=True):
        if len(selected) >= max_crops:
            break
        if any(abs(x - old_x) < min_distance and abs(y - old_y) < min_distance for _, old_x, old_y in selected):
            continue
        selected.append((f"content-{len(selected) + 1}", x, y))
    return selected or _crop_positions(width, height, crop_size)[:max_crops]


def _to_display(image_linear: np.ndarray) -> Image.Image:
    srgb = linear_to_srgb(image_linear)
    uint8 = np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5
    return Image.fromarray(uint8.astype(np.uint8), mode="RGB")


def _diff_display(original_linear: np.ndarray, restored_linear: np.ndarray, scale: float) -> Image.Image:
    diff = np.abs(restored_linear - original_linear) * float(scale)
    diff = np.clip(diff, 0.0, 1.0)
    uint8 = diff * 255.0 + 0.5
    return Image.fromarray(uint8.astype(np.uint8), mode="RGB")


def _label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    font = ImageFont.load_default()
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 4
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def _run_crop(crop_linear: np.ndarray, cfg: DeblurConfig, weights: Path) -> np.ndarray:
    pipeline = DeblurPipeline(cfg)
    return pipeline.run_array(crop_linear, weights=weights)


def _choose(value, fallback):
    return fallback if value is None else value


def make_contact_sheet(args: argparse.Namespace) -> None:
    source_srgb = _load_display_source(args.input, max_side=args.max_source_side)
    source_linear = srgb_to_linear(source_srgb)
    height, width = source_linear.shape[:2]
    crop_size = min(args.crop_size, width, height)
    if args.selection == "fixed":
        positions = _crop_positions(width, height, crop_size)[: args.max_crops]
    else:
        positions = _content_crop_positions(source_linear, crop_size, args.max_crops)

    stage5_cfg, stage5_weights = load_preset(args.preset)
    stage5_weights = args.weights or stage5_weights or DPDD_GUARD_CHECKPOINT
    common = dict(
        device=args.device or stage5_cfg.device,
        tile_size=args.tile_size or min(crop_size, stage5_cfg.tile_size or crop_size),
        overlap=min(args.overlap, crop_size // 3),
        context=min(args.context, max(0, crop_size // 8)),
        input_transfer="linear",
        output_transfer="linear",
        use_reference=False,
        verbose=False,
        prefer_vips=False,
    )
    stage4_cfg = DeblurConfig(
        **common,
        residual_scale=0.55,
        max_residual=0.08,
        artifact_safe=True,
        artifact_edge_suppression=0.45,
        artifact_highlight_suppression=0.65,
    )
    safe_cfg = replace(
        stage5_cfg,
        **common,
        residual_scale=args.safe_residual_scale,
        max_residual=args.safe_max_residual,
        artifact_safe=True,
        detail_boost_amount=args.safe_detail_boost_amount,
        detail_boost_radius=args.detail_boost_radius,
        detail_boost_threshold=args.detail_boost_threshold,
        detail_boost_max_residual=args.detail_boost_max_residual,
        detail_boost_residual_weight=args.detail_boost_residual_weight,
        detail_boost_soft_edge_suppression=args.detail_boost_soft_edge_suppression,
        adaptive_residual_amount=args.safe_adaptive_residual_amount,
        adaptive_residual_radius=args.adaptive_residual_radius,
        adaptive_residual_percentile=args.adaptive_residual_percentile,
        adaptive_residual_max_scale=args.adaptive_residual_max_scale,
        adaptive_blur_weight=args.adaptive_blur_weight,
        adaptive_blur_radius=args.adaptive_blur_radius,
        adaptive_blur_percentile=args.adaptive_blur_percentile,
        defocus_map_amount=args.safe_defocus_map_amount,
        defocus_map_radius=args.defocus_map_radius,
        defocus_map_percentile=args.defocus_map_percentile,
        defocus_map_max_scale=args.defocus_map_max_scale,
        defocus_map_detail_weight=args.defocus_map_detail_weight,
        local_contrast_amount=args.safe_local_contrast_amount,
        local_contrast_radius=args.local_contrast_radius,
        local_contrast_max_residual=args.local_contrast_max_residual,
        local_contrast_defocus_weight=args.local_contrast_defocus_weight,
        local_contrast_residual_weight=args.local_contrast_residual_weight,
        soft_edge_refine_amount=args.safe_soft_edge_refine_amount,
        soft_edge_refine_radius=args.soft_edge_refine_radius,
        soft_edge_refine_max_residual=args.soft_edge_refine_max_residual,
        soft_edge_refine_defocus_weight=args.soft_edge_refine_defocus_weight,
        soft_edge_refine_halo_suppression=args.soft_edge_refine_halo_suppression,
        soft_edge_tone_amount=args.safe_soft_edge_tone_amount,
        soft_edge_tone_radius=args.soft_edge_tone_radius,
        soft_edge_tone_max_delta=args.soft_edge_tone_max_delta,
        soft_edge_tone_defocus_weight=args.soft_edge_tone_defocus_weight,
        soft_edge_tone_halo_suppression=args.soft_edge_tone_halo_suppression,
        dark_halo_guard_amount=args.safe_dark_halo_guard_amount,
        dark_halo_guard_max_darken=args.dark_halo_guard_max_darken,
        dark_halo_guard_radius=args.dark_halo_guard_radius,
        dark_halo_guard_defocus_weight=args.dark_halo_guard_defocus_weight,
        petal_texture_amount=_choose(args.safe_petal_texture_amount, stage5_cfg.petal_texture_amount),
        petal_texture_max_delta=_choose(args.petal_texture_max_delta, stage5_cfg.petal_texture_max_delta),
        petal_texture_spacing=_choose(args.petal_texture_spacing, stage5_cfg.petal_texture_spacing),
        petal_texture_angle_deg=_choose(args.petal_texture_angle_deg, stage5_cfg.petal_texture_angle_deg),
        petal_texture_luma_min=_choose(args.petal_texture_luma_min, stage5_cfg.petal_texture_luma_min),
        petal_texture_pink_threshold=_choose(
            args.petal_texture_pink_threshold,
            stage5_cfg.petal_texture_pink_threshold,
        ),
        petal_texture_mask_blur_radius=_choose(
            args.petal_texture_mask_blur_radius,
            stage5_cfg.petal_texture_mask_blur_radius,
        ),
        petal_texture_defocus_weight=_choose(
            args.petal_texture_defocus_weight,
            stage5_cfg.petal_texture_defocus_weight,
        ),
        petal_texture_soft_edge_weight=_choose(
            args.petal_texture_soft_edge_weight,
            stage5_cfg.petal_texture_soft_edge_weight,
        ),
        petal_edge_clarity_amount=_choose(
            args.safe_petal_edge_clarity_amount,
            stage5_cfg.petal_edge_clarity_amount,
        ),
        petal_edge_clarity_radius=_choose(args.petal_edge_clarity_radius, stage5_cfg.petal_edge_clarity_radius),
        petal_edge_clarity_max_delta=_choose(
            args.petal_edge_clarity_max_delta,
            stage5_cfg.petal_edge_clarity_max_delta,
        ),
        petal_edge_clarity_soft_edge_weight=_choose(
            args.petal_edge_clarity_soft_edge_weight,
            stage5_cfg.petal_edge_clarity_soft_edge_weight,
        ),
        petal_detail_amount=_choose(args.safe_petal_detail_amount, stage5_cfg.petal_detail_amount),
        petal_detail_max_delta=_choose(args.petal_detail_max_delta, stage5_cfg.petal_detail_max_delta),
        petal_detail_scale=_choose(args.petal_detail_scale, stage5_cfg.petal_detail_scale),
        petal_detail_fine_scale=_choose(args.petal_detail_fine_scale, stage5_cfg.petal_detail_fine_scale),
        petal_detail_edge_suppression=_choose(
            args.petal_detail_edge_suppression,
            stage5_cfg.petal_detail_edge_suppression,
        ),
        petal_detail_luma_mix=_choose(args.petal_detail_luma_mix, stage5_cfg.petal_detail_luma_mix),
        petal_detail_chroma_mix=_choose(args.petal_detail_chroma_mix, stage5_cfg.petal_detail_chroma_mix),
    )
    strong_cfg = replace(
        stage5_cfg,
        **common,
        residual_scale=args.strong_residual_scale,
        max_residual=args.strong_max_residual,
        artifact_safe=args.strong_artifact_safe,
        detail_boost_amount=args.strong_detail_boost_amount,
        detail_boost_radius=args.detail_boost_radius,
        detail_boost_threshold=args.detail_boost_threshold,
        detail_boost_max_residual=args.detail_boost_max_residual,
        detail_boost_residual_weight=args.detail_boost_residual_weight,
        detail_boost_soft_edge_suppression=args.detail_boost_soft_edge_suppression,
        adaptive_residual_amount=args.strong_adaptive_residual_amount,
        adaptive_residual_radius=args.adaptive_residual_radius,
        adaptive_residual_percentile=args.adaptive_residual_percentile,
        adaptive_residual_max_scale=args.adaptive_residual_max_scale,
        adaptive_blur_weight=args.adaptive_blur_weight,
        adaptive_blur_radius=args.adaptive_blur_radius,
        adaptive_blur_percentile=args.adaptive_blur_percentile,
        defocus_map_amount=args.strong_defocus_map_amount,
        defocus_map_radius=args.defocus_map_radius,
        defocus_map_percentile=args.defocus_map_percentile,
        defocus_map_max_scale=args.defocus_map_max_scale,
        defocus_map_detail_weight=args.defocus_map_detail_weight,
        local_contrast_amount=args.strong_local_contrast_amount,
        local_contrast_radius=args.local_contrast_radius,
        local_contrast_max_residual=args.local_contrast_max_residual,
        local_contrast_defocus_weight=args.local_contrast_defocus_weight,
        local_contrast_residual_weight=args.local_contrast_residual_weight,
        soft_edge_refine_amount=args.strong_soft_edge_refine_amount,
        soft_edge_refine_radius=args.soft_edge_refine_radius,
        soft_edge_refine_max_residual=args.soft_edge_refine_max_residual,
        soft_edge_refine_defocus_weight=args.soft_edge_refine_defocus_weight,
        soft_edge_refine_halo_suppression=args.soft_edge_refine_halo_suppression,
        soft_edge_tone_amount=args.strong_soft_edge_tone_amount,
        soft_edge_tone_radius=args.soft_edge_tone_radius,
        soft_edge_tone_max_delta=args.soft_edge_tone_max_delta,
        soft_edge_tone_defocus_weight=args.soft_edge_tone_defocus_weight,
        soft_edge_tone_halo_suppression=args.soft_edge_tone_halo_suppression,
        dark_halo_guard_amount=args.strong_dark_halo_guard_amount,
        dark_halo_guard_max_darken=args.dark_halo_guard_max_darken,
        dark_halo_guard_radius=args.dark_halo_guard_radius,
        dark_halo_guard_defocus_weight=args.dark_halo_guard_defocus_weight,
        petal_texture_amount=_choose(args.strong_petal_texture_amount, stage5_cfg.petal_texture_amount),
        petal_texture_max_delta=_choose(args.petal_texture_max_delta, stage5_cfg.petal_texture_max_delta),
        petal_texture_spacing=_choose(args.petal_texture_spacing, stage5_cfg.petal_texture_spacing),
        petal_texture_angle_deg=_choose(args.petal_texture_angle_deg, stage5_cfg.petal_texture_angle_deg),
        petal_texture_luma_min=_choose(args.petal_texture_luma_min, stage5_cfg.petal_texture_luma_min),
        petal_texture_pink_threshold=_choose(
            args.petal_texture_pink_threshold,
            stage5_cfg.petal_texture_pink_threshold,
        ),
        petal_texture_mask_blur_radius=_choose(
            args.petal_texture_mask_blur_radius,
            stage5_cfg.petal_texture_mask_blur_radius,
        ),
        petal_texture_defocus_weight=_choose(
            args.petal_texture_defocus_weight,
            stage5_cfg.petal_texture_defocus_weight,
        ),
        petal_texture_soft_edge_weight=_choose(
            args.petal_texture_soft_edge_weight,
            stage5_cfg.petal_texture_soft_edge_weight,
        ),
        petal_edge_clarity_amount=_choose(
            args.strong_petal_edge_clarity_amount,
            stage5_cfg.petal_edge_clarity_amount,
        ),
        petal_edge_clarity_radius=_choose(args.petal_edge_clarity_radius, stage5_cfg.petal_edge_clarity_radius),
        petal_edge_clarity_max_delta=_choose(
            args.petal_edge_clarity_max_delta,
            stage5_cfg.petal_edge_clarity_max_delta,
        ),
        petal_edge_clarity_soft_edge_weight=_choose(
            args.petal_edge_clarity_soft_edge_weight,
            stage5_cfg.petal_edge_clarity_soft_edge_weight,
        ),
        petal_detail_amount=_choose(args.strong_petal_detail_amount, stage5_cfg.petal_detail_amount),
        petal_detail_max_delta=_choose(args.petal_detail_max_delta, stage5_cfg.petal_detail_max_delta),
        petal_detail_scale=_choose(args.petal_detail_scale, stage5_cfg.petal_detail_scale),
        petal_detail_fine_scale=_choose(args.petal_detail_fine_scale, stage5_cfg.petal_detail_fine_scale),
        petal_detail_edge_suppression=_choose(
            args.petal_detail_edge_suppression,
            stage5_cfg.petal_detail_edge_suppression,
        ),
        petal_detail_luma_mix=_choose(args.petal_detail_luma_mix, stage5_cfg.petal_detail_luma_mix),
        petal_detail_chroma_mix=_choose(args.petal_detail_chroma_mix, stage5_cfg.petal_detail_chroma_mix),
    )

    if args.diagnostic:
        columns = [
            ("original", None, None, "image"),
            (f"{args.candidate_label} safe", safe_cfg, stage5_weights, "image"),
            (f"safe diff x{args.diff_scale:g}", safe_cfg, stage5_weights, "diff"),
            (f"{args.candidate_label} strong", strong_cfg, stage5_weights, "image"),
            (f"strong diff x{args.diff_scale:g}", strong_cfg, stage5_weights, "diff"),
        ]
    else:
        columns = [
            ("original", None, None, "image"),
            ("stage4 safe", stage4_cfg, args.stage4_weights, "image"),
            (f"{args.candidate_label} safe", safe_cfg, stage5_weights, "image"),
            (f"{args.candidate_label} strong", strong_cfg, stage5_weights, "image"),
        ]
    cell = crop_size
    header_h = 28
    gap = 8
    sheet_w = len(columns) * cell + (len(columns) + 1) * gap
    sheet_h = len(positions) * (cell + header_h) + (len(positions) + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for row_index, (position_label, x, y) in enumerate(positions):
        crop = np.ascontiguousarray(source_linear[y : y + crop_size, x : x + crop_size])
        top = gap + row_index * (cell + header_h + gap)
        for col_index, (label, cfg, weights, mode) in enumerate(columns):
            left = gap + col_index * (cell + gap)
            if cfg is None or weights is None:
                output = crop
            else:
                output = _run_crop(crop, cfg, Path(weights))
            if mode == "diff":
                tile = _diff_display(crop, output, args.diff_scale)
            else:
                tile = _to_display(output)
            sheet.paste(tile, (left, top + header_h))
            _label(draw, left + 4, top + 7, f"{position_label} / {label}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=args.quality)
    print(f"wrote {args.output}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create visual crop comparisons for defocus restoration checkpoints.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", default="stage5")
    parser.add_argument("--candidate-label", default="stage5")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--stage4-weights", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--max-crops", type=int, default=5)
    parser.add_argument("--selection", choices=["content", "fixed"], default="content")
    parser.add_argument("--max-source-side", type=int, help="Downsample before selecting crops. Omit to use original pixels.")
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--safe-residual-scale", type=float, default=0.85)
    parser.add_argument("--safe-max-residual", type=float, default=0.14)
    parser.add_argument("--safe-detail-boost-amount", type=float, default=0.0)
    parser.add_argument("--strong-residual-scale", type=float, default=1.15)
    parser.add_argument("--strong-max-residual", type=float, default=0.20)
    parser.add_argument("--strong-detail-boost-amount", type=float, default=0.0)
    parser.add_argument("--detail-boost-radius", type=int, default=2)
    parser.add_argument("--detail-boost-threshold", type=float, default=0.10)
    parser.add_argument("--detail-boost-max-residual", type=float, default=0.08)
    parser.add_argument("--detail-boost-residual-weight", type=float, default=0.0)
    parser.add_argument("--detail-boost-soft-edge-suppression", type=float, default=0.0)
    parser.add_argument("--safe-adaptive-residual-amount", type=float, default=0.0)
    parser.add_argument("--strong-adaptive-residual-amount", type=float, default=0.0)
    parser.add_argument("--adaptive-residual-radius", type=int, default=6)
    parser.add_argument("--adaptive-residual-percentile", type=float, default=92.0)
    parser.add_argument("--adaptive-residual-max-scale", type=float, default=1.35)
    parser.add_argument("--adaptive-blur-weight", type=float, default=0.0)
    parser.add_argument("--adaptive-blur-radius", type=int, default=4)
    parser.add_argument("--adaptive-blur-percentile", type=float, default=90.0)
    parser.add_argument("--safe-defocus-map-amount", type=float, default=0.0)
    parser.add_argument("--strong-defocus-map-amount", type=float, default=0.0)
    parser.add_argument("--defocus-map-radius", type=int, default=7)
    parser.add_argument("--defocus-map-percentile", type=float, default=90.0)
    parser.add_argument("--defocus-map-max-scale", type=float, default=1.20)
    parser.add_argument("--defocus-map-detail-weight", type=float, default=0.0)
    parser.add_argument("--safe-local-contrast-amount", type=float, default=0.0)
    parser.add_argument("--strong-local-contrast-amount", type=float, default=0.0)
    parser.add_argument("--local-contrast-radius", type=int, default=8)
    parser.add_argument("--local-contrast-max-residual", type=float)
    parser.add_argument("--local-contrast-defocus-weight", type=float, default=0.0)
    parser.add_argument("--local-contrast-residual-weight", type=float, default=0.0)
    parser.add_argument("--safe-soft-edge-refine-amount", type=float, default=0.0)
    parser.add_argument("--strong-soft-edge-refine-amount", type=float, default=0.0)
    parser.add_argument("--soft-edge-refine-radius", type=int, default=2)
    parser.add_argument("--soft-edge-refine-max-residual", type=float)
    parser.add_argument("--soft-edge-refine-defocus-weight", type=float, default=0.0)
    parser.add_argument("--soft-edge-refine-halo-suppression", type=float, default=0.0)
    parser.add_argument("--safe-soft-edge-tone-amount", type=float, default=0.0)
    parser.add_argument("--strong-soft-edge-tone-amount", type=float, default=0.0)
    parser.add_argument("--soft-edge-tone-radius", type=int, default=3)
    parser.add_argument("--soft-edge-tone-max-delta", type=float)
    parser.add_argument("--soft-edge-tone-defocus-weight", type=float, default=0.0)
    parser.add_argument("--soft-edge-tone-halo-suppression", type=float, default=0.0)
    parser.add_argument("--safe-dark-halo-guard-amount", type=float, default=0.0)
    parser.add_argument("--strong-dark-halo-guard-amount", type=float, default=0.0)
    parser.add_argument("--dark-halo-guard-max-darken", type=float, default=0.02)
    parser.add_argument("--dark-halo-guard-radius", type=int, default=2)
    parser.add_argument("--dark-halo-guard-defocus-weight", type=float, default=0.0)
    parser.add_argument("--safe-petal-texture-amount", type=float)
    parser.add_argument("--strong-petal-texture-amount", type=float)
    parser.add_argument("--petal-texture-max-delta", type=float)
    parser.add_argument("--petal-texture-spacing", type=float)
    parser.add_argument("--petal-texture-angle-deg", type=float)
    parser.add_argument("--petal-texture-luma-min", type=float)
    parser.add_argument("--petal-texture-pink-threshold", type=float)
    parser.add_argument("--petal-texture-mask-blur-radius", type=int)
    parser.add_argument("--petal-texture-defocus-weight", type=float)
    parser.add_argument("--petal-texture-soft-edge-weight", type=float)
    parser.add_argument("--safe-petal-edge-clarity-amount", type=float)
    parser.add_argument("--strong-petal-edge-clarity-amount", type=float)
    parser.add_argument("--petal-edge-clarity-radius", type=int)
    parser.add_argument("--petal-edge-clarity-max-delta", type=float)
    parser.add_argument("--petal-edge-clarity-soft-edge-weight", type=float)
    parser.add_argument("--safe-petal-detail-amount", type=float)
    parser.add_argument("--strong-petal-detail-amount", type=float)
    parser.add_argument("--petal-detail-max-delta", type=float)
    parser.add_argument("--petal-detail-scale", type=float)
    parser.add_argument("--petal-detail-fine-scale", type=float)
    parser.add_argument("--petal-detail-edge-suppression", type=float)
    parser.add_argument("--petal-detail-luma-mix", type=float)
    parser.add_argument("--petal-detail-chroma-mix", type=float)
    parser.add_argument("--strong-artifact-safe", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="Show amplified residual-difference columns.")
    parser.add_argument("--diff-scale", type=float, default=12.0)
    parser.add_argument("--quality", type=int, default=95)
    return parser


def main(argv: list[str] | None = None) -> None:
    make_contact_sheet(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
