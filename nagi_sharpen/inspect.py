from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .blur_detection import BlurReport, blur_metrics, detect_blur_from_source
from .color import decode_transfer, encode_transfer
from .image_io import open_image_source, save_rgb_array
from .motion_deconv import auto_motion_wiener_deblur
from .tile_inference import DeblurConfig, DeblurPipeline, defocus_activity_map


@dataclass(frozen=True)
class TileBlurRow:
    index: int
    x: int
    y: int
    width: int
    height: int
    blur_score: float
    motion_score: float
    laplacian_variance: float
    tenengrad: float
    high_frequency_ratio: float
    anisotropy: float
    blur_kind: str
    estimated_motion_angle_deg: float | None


def iter_grid(width: int, height: int, tile_size: int, stride: int) -> list[tuple[int, int, int, int]]:
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    if not xs or xs[-1] != max(0, width - tile_size):
        xs.append(max(0, width - tile_size))
    if not ys or ys[-1] != max(0, height - tile_size):
        ys.append(max(0, height - tile_size))
    return [(x, y, min(tile_size, width - x), min(tile_size, height - y)) for y in ys for x in xs]


def motion_candidate_score(metrics: dict[str, float | None]) -> float:
    blur_score = float(metrics["blur_score"])
    tenengrad = float(metrics["tenengrad"])
    anisotropy = float(metrics["anisotropy"])

    texture = float(np.clip(tenengrad / 0.00025, 0.0, 1.0))
    direction = float(np.clip((anisotropy - 0.08) / 0.40, 0.0, 1.0))
    visible_signal = max(0.15, texture)
    return float(blur_score * (0.75 * direction + 0.25 * texture) * visible_signal)


def classify_blur_kind(metrics: dict[str, float | None]) -> str:
    blur_score = float(metrics["blur_score"])
    tenengrad = float(metrics["tenengrad"])
    high_frequency_ratio = float(metrics["high_frequency_ratio"])
    anisotropy = float(metrics["anisotropy"])
    motion_score = motion_candidate_score(metrics)

    if blur_score < 45.0:
        return "sharp_or_ok"
    if motion_score >= 45.0 and anisotropy >= 0.18 and tenengrad >= 0.00015:
        return "motion_candidate"
    if tenengrad < 0.00018 or high_frequency_ratio < 0.018 or anisotropy < 0.10:
        return "defocus_or_low_texture"
    return "uncertain"


def inspect_image(args: argparse.Namespace) -> tuple[BlurReport, list[TileBlurRow]]:
    rows: list[TileBlurRow] = []
    stride = args.stride or args.tile_size
    with open_image_source(args.input, prefer_vips=not args.no_vips, convert_to_srgb=not args.preserve_file_color_space) as source:
        report = detect_blur_from_source(source, sample_max_size=args.sample_max_size)
        for index, (x, y, width, height) in enumerate(iter_grid(source.width, source.height, args.tile_size, stride), start=1):
            tile = decode_transfer(source.read_region(x, y, width, height), args.input_transfer)
            metrics = blur_metrics(tile)
            rows.append(
                TileBlurRow(
                    index=index,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    blur_score=float(metrics["blur_score"]),
                    motion_score=motion_candidate_score(metrics),
                    laplacian_variance=float(metrics["laplacian_variance"]),
                    tenengrad=float(metrics["tenengrad"]),
                    high_frequency_ratio=float(metrics["high_frequency_ratio"]),
                    anisotropy=float(metrics["anisotropy"]),
                    blur_kind=classify_blur_kind(metrics),
                    estimated_motion_angle_deg=metrics["estimated_motion_angle_deg"],
                )
            )
            if not args.quiet and (index == 1 or index % 25 == 0):
                print(f"inspected {index} tiles", flush=True)
    if args.rank_by == "motion":
        rows.sort(key=lambda row: row.motion_score, reverse=True)
    else:
        rows.sort(key=lambda row: row.blur_score, reverse=True)
    return report, rows


def write_report(args: argparse.Namespace, report: BlurReport, rows: list[TileBlurRow]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "input": str(args.input),
        "width": report.width,
        "height": report.height,
        "global_blur_score": report.blur_score,
        "global_is_blurry": report.is_blurry,
        "tile_count": len(rows),
        "rank_by": args.rank_by,
        "top_tiles": [asdict(row) for row in rows[: max(16, args.preview_count)]],
    }
    (args.output_dir / "inspect_summary.json").write_text(json.dumps(summary, indent=2))
    with (args.output_dir / "tile_blur.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TileBlurRow.__annotations__))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_tile_map(args: argparse.Namespace, rows: list[TileBlurRow]) -> None:
    if not args.write_map or not rows:
        return
    colors = {
        "motion_candidate": (255, 160, 40),
        "defocus_or_low_texture": (70, 140, 255),
        "sharp_or_ok": (70, 210, 110),
        "uncertain": (180, 180, 180),
    }
    with open_image_source(args.input, prefer_vips=not args.no_vips, convert_to_srgb=not args.preserve_file_color_space) as source:
        base = Image.fromarray((np.clip(source.read_resized(args.map_max_size), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(base, mode="RGBA")
        sx = base.width / source.width
        sy = base.height / source.height
        for row in rows:
            color = colors.get(row.blur_kind, (180, 180, 180))
            x0 = round(row.x * sx)
            y0 = round(row.y * sy)
            x1 = round((row.x + row.width) * sx)
            y1 = round((row.y + row.height) * sy)
            draw.rectangle((x0, y0, x1, y1), outline=color + (230,), width=3)
            draw.rectangle((x0, y0, x1, y1), fill=color + (32,))
        base.save(args.output_dir / "tile_map.jpg", quality=92)


def write_defocus_map(args: argparse.Namespace) -> None:
    if not args.write_defocus_map:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = DeblurConfig(
        defocus_map_radius=args.defocus_map_radius,
        defocus_map_percentile=args.defocus_map_percentile,
    )
    with open_image_source(args.input, prefer_vips=not args.no_vips, convert_to_srgb=not args.preserve_file_color_space) as source:
        image = decode_transfer(source.read_resized(args.map_max_size), args.input_transfer)
        activity = defocus_activity_map(image, cfg)
        gray = Image.fromarray((np.clip(activity, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="L")
        gray.save(args.output_dir / "defocus_map.png")


def _write_contact_sheet(preview_paths: list[list[Path]], output_path: Path, thumb_width: int = 320) -> None:
    if not preview_paths:
        return
    loaded_rows: list[list[Image.Image]] = []
    for row in preview_paths:
        images = []
        for path in row:
            image = Image.open(path).convert("RGB")
            scale = thumb_width / image.width
            thumb_size = (thumb_width, max(1, round(image.height * scale)))
            images.append(image.resize(thumb_size, Image.Resampling.LANCZOS))
        loaded_rows.append(images)

    cols = max(len(row) for row in loaded_rows)
    row_heights = [max(image.height for image in row) for row in loaded_rows]
    width = cols * thumb_width
    height = sum(row_heights)
    sheet = Image.new("RGB", (width, height), (18, 18, 18))
    y = 0
    for row, row_height in zip(loaded_rows, row_heights):
        for x_index, image in enumerate(row):
            sheet.paste(image, (x_index * thumb_width, y))
        y += row_height
    sheet.save(output_path, quality=92)


def write_previews(args: argparse.Namespace, rows: list[TileBlurRow]) -> None:
    if args.preview_count <= 0:
        return
    preview_dir = args.output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    pipeline = None
    if args.preview_deblur:
        use_classical = args.classical or args.weights is None
        config = DeblurConfig(
            tile_size=args.preview_tile_size,
            overlap=args.preview_overlap,
            context=args.preview_context,
            device=args.device,
            gpu_memory_mb=args.gpu_memory_mb,
            classical=use_classical,
            classical_amount=args.classical_amount,
            use_reference=not args.no_reference,
            reference_max_size=args.reference_max_size,
            residual_scale=args.residual_scale,
            max_residual=args.max_residual,
            artifact_safe=args.artifact_safe,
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
            input_transfer=args.input_transfer,
            output_transfer="linear",
            verbose=False,
        )
        pipeline = DeblurPipeline(config)

    with open_image_source(args.input, prefer_vips=not args.no_vips, convert_to_srgb=not args.preserve_file_color_space) as source:
        contact_rows: list[list[Path]] = []
        prior_rows: list[dict[str, float | int | str | None]] = []
        for rank, row in enumerate(rows[: args.preview_count], start=1):
            raw_crop = source.read_region(row.x, row.y, row.width, row.height)
            crop = decode_transfer(raw_crop, args.input_transfer)
            stem = f"{rank:02d}_motion_{row.motion_score:.1f}_blur_{row.blur_score:.1f}_x{row.x}_y{row.y}"
            row_paths = [preview_dir / f"{stem}_input.png"]
            save_rgb_array(row_paths[0], encode_transfer(crop, args.preview_output_transfer))
            if pipeline is not None:
                output = pipeline.run_array(raw_crop, weights=args.weights)
                row_paths.append(preview_dir / f"{stem}_deblur.png")
                save_rgb_array(row_paths[-1], encode_transfer(output, args.preview_output_transfer))
                if args.preview_diff_gain > 0:
                    diff = np.abs(output - crop) * float(args.preview_diff_gain)
                    row_paths.append(preview_dir / f"{stem}_diff_x{args.preview_diff_gain:g}.png")
                    save_rgb_array(row_paths[-1], encode_transfer(diff, args.preview_output_transfer))
            if args.preview_prior:
                prior, info = auto_motion_wiener_deblur(
                    crop,
                    angle_hint=args.prior_angle if args.prior_angle is not None else row.estimated_motion_angle_deg,
                    length=args.prior_length,
                    balance=args.prior_balance,
                    amount=args.prior_amount,
                    max_residual=args.prior_max_residual,
                    angle_step=args.prior_angle_step,
                    method=args.prior_method,
                    edge_floor=args.prior_edge_floor,
                    residual_highpass_radius=args.prior_highpass_radius,
                )
                row_paths.append(preview_dir / f"{stem}_prior.png")
                save_rgb_array(row_paths[-1], encode_transfer(prior, args.preview_output_transfer))
                if args.preview_diff_gain > 0:
                    prior_diff = np.abs(prior - crop) * float(args.preview_diff_gain)
                    row_paths.append(preview_dir / f"{stem}_prior_diff_x{args.preview_diff_gain:g}.png")
                    save_rgb_array(row_paths[-1], encode_transfer(prior_diff, args.preview_output_transfer))
                prior_rows.append(
                    {
                        "rank": rank,
                        "x": row.x,
                        "y": row.y,
                        "motion_score": row.motion_score,
                        "source_angle_deg": row.estimated_motion_angle_deg,
                        "chosen_angle_deg": info.angle_deg,
                        "length": info.length,
                        "balance": info.balance,
                        "method": args.prior_method,
                        "score": info.score,
                    }
                )
            contact_rows.append(row_paths)
        _write_contact_sheet(contact_rows, args.output_dir / "contact_sheet.jpg")
        if prior_rows:
            (args.output_dir / "prior_summary.json").write_text(json.dumps(prior_rows, indent=2))


def add_inspect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/inspect_large"))
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--sample-max-size", type=int, default=2048)
    parser.add_argument("--input-transfer", choices=["srgb", "linear"], default="srgb")
    parser.add_argument("--preserve-file-color-space", action="store_true")
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--rank-by", choices=["motion", "blur"], default="motion")
    parser.add_argument("--write-map", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--write-defocus-map", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--map-max-size", type=int, default=1600)
    parser.add_argument("--preview-output-transfer", choices=["srgb", "linear"], default="srgb")
    parser.add_argument("--preview-diff-gain", type=float, default=8.0)
    parser.add_argument("--preview-deblur", action="store_true")
    parser.add_argument("--preview-prior", action="store_true", help="Also write a local motion-PSF Wiener candidate.")
    parser.add_argument("--prior-method", choices=["unsharp", "wiener"], default="unsharp")
    parser.add_argument("--prior-angle", type=float, help="Override motion deconvolution angle in degrees.")
    parser.add_argument("--prior-angle-step", type=int, default=15)
    parser.add_argument("--prior-length", type=int, default=15)
    parser.add_argument("--prior-balance", type=float, default=0.006)
    parser.add_argument("--prior-amount", type=float, default=1.8)
    parser.add_argument("--prior-max-residual", type=float, default=0.12)
    parser.add_argument("--prior-edge-floor", type=float, default=0.0)
    parser.add_argument("--prior-highpass-radius", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--classical", action="store_true")
    parser.add_argument("--classical-amount", type=float, default=0.65)
    parser.add_argument("--preview-tile-size", type=int, default=512)
    parser.add_argument("--preview-overlap", type=int, default=96)
    parser.add_argument("--preview-context", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-memory-mb", type=int, default=8192)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--reference-max-size", type=int, default=1024)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--max-residual", type=float)
    parser.add_argument("--artifact-safe", action="store_true")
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
    parser.add_argument("--no-vips", action="store_true")
    parser.add_argument("--quiet", action="store_true")


def inspect_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect large partially blurred images without ground truth.")
    add_inspect_arguments(parser)
    args = parser.parse_args(argv)
    report, rows = inspect_image(args)
    write_report(args, report, rows)
    write_tile_map(args, rows)
    write_defocus_map(args)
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
    inspect_main()
