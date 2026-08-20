from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .color import as_float32_image, decode_transfer
from .datasets import (
    ImagePair,
    find_custom_pairs,
    find_dpdd_pairs,
    find_mixed_pair_groups,
    find_realblur_pairs,
    find_reloblur_pairs,
    find_rsblur_pairs,
    pairs_from_file,
)
from .metrics import psnr
from .tile_inference import DeblurConfig, DeblurPipeline


@dataclass(frozen=True)
class EvaluationRow:
    index: int
    blur_path: str
    sharp_path: str
    width: int
    height: int
    baseline_psnr: float
    deblur_psnr: float
    delta_psnr: float


def load_rgb_float(path: Path) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return as_float32_image(np.asarray(image))


def center_crop_pair(blur: np.ndarray, sharp: np.ndarray, crop_size: int | None) -> tuple[np.ndarray, np.ndarray]:
    height = min(blur.shape[0], sharp.shape[0])
    width = min(blur.shape[1], sharp.shape[1])
    blur = blur[:height, :width]
    sharp = sharp[:height, :width]
    if not crop_size or crop_size <= 0:
        return np.ascontiguousarray(blur), np.ascontiguousarray(sharp)

    crop_h = min(crop_size, height)
    crop_w = min(crop_size, width)
    y0 = (height - crop_h) // 2
    x0 = (width - crop_w) // 2
    return (
        np.ascontiguousarray(blur[y0 : y0 + crop_h, x0 : x0 + crop_w]),
        np.ascontiguousarray(sharp[y0 : y0 + crop_h, x0 : x0 + crop_w]),
    )


def load_pairs(args: argparse.Namespace) -> list[ImagePair]:
    root = Path(args.data)
    if args.pairs_file:
        pairs = pairs_from_file(root, args.pairs_file)
    elif args.blur_dir and args.sharp_dir:
        pairs = find_custom_pairs(args.blur_dir, args.sharp_dir)
    elif args.dataset == "reloblur":
        pairs = find_reloblur_pairs(root)
    elif args.dataset == "rsblur":
        pairs = find_rsblur_pairs(root, blur_source=args.rsblur_source)
    elif args.dataset == "dpdd":
        pairs = find_dpdd_pairs(root, split=args.split, view=args.dpdd_view)
    elif args.dataset == "mixed":
        groups = find_mixed_pair_groups(
            root,
            mixes=args.mix or ["reloblur", "rsblur"],
            realblur_subset=args.subset,
            realblur_split=args.split,
            rsblur_blur_source=args.rsblur_source,
        )
        pairs = [pair for group in groups for pair in group.pairs]
    else:
        pairs = find_realblur_pairs(root, subset=args.subset, split=args.split)

    if args.seed is not None:
        rng = random.Random(args.seed)
        pairs = pairs[:]
        rng.shuffle(pairs)
    if args.max_images:
        pairs = pairs[: args.max_images]
    return pairs


def evaluate_pairs(args: argparse.Namespace) -> list[EvaluationRow]:
    weights = args.weights
    use_classical = args.classical or weights is None
    config = DeblurConfig(
        tile_size=args.tile_size,
        overlap=args.overlap,
        context=args.context,
        device=args.device,
        gpu_memory_mb=args.gpu_memory_mb,
        amp=not args.no_amp,
        classical=use_classical,
        classical_amount=args.classical_amount,
        use_reference=not args.no_reference,
        reference_max_size=args.reference_max_size,
        reference_correction_strength=args.reference_correction_strength,
        reference_strength_mix=args.reference_strength_mix,
        fullres_strength_mix=args.fullres_strength_mix,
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
        input_transfer=args.source_transfer,
        output_transfer="linear",
        verbose=not args.quiet,
    )
    pipeline = DeblurPipeline(config)
    rows: list[EvaluationRow] = []

    for index, pair in enumerate(load_pairs(args), start=1):
        blur_raw = load_rgb_float(pair.blur)
        sharp_raw = load_rgb_float(pair.sharp)
        blur_raw, sharp_raw = center_crop_pair(blur_raw, sharp_raw, args.crop_size)

        sharp = decode_transfer(sharp_raw, args.source_transfer)
        baseline = decode_transfer(blur_raw, args.source_transfer)
        prediction = pipeline.run_array(blur_raw, weights=weights)

        baseline_score = psnr(baseline, sharp, data_range=args.data_range)
        deblur_score = psnr(prediction, sharp, data_range=args.data_range)
        row = EvaluationRow(
            index=index,
            blur_path=str(pair.blur),
            sharp_path=str(pair.sharp),
            width=int(blur_raw.shape[1]),
            height=int(blur_raw.shape[0]),
            baseline_psnr=baseline_score,
            deblur_psnr=deblur_score,
            delta_psnr=deblur_score - baseline_score,
        )
        rows.append(row)
        if not args.quiet:
            print(
                f"{index:04d} baseline={baseline_score:.3f} "
                f"deblur={deblur_score:.3f} delta={row.delta_psnr:+.3f} "
                f"{pair.blur.name}",
                flush=True,
            )
    return rows


def summarize(rows: list[EvaluationRow]) -> dict[str, float | int]:
    if not rows:
        return {"count": 0}
    baseline = np.array([row.baseline_psnr for row in rows], dtype=np.float64)
    deblur = np.array([row.deblur_psnr for row in rows], dtype=np.float64)
    delta = deblur - baseline
    return {
        "count": len(rows),
        "baseline_psnr_mean": float(np.mean(baseline)),
        "deblur_psnr_mean": float(np.mean(deblur)),
        "delta_psnr_mean": float(np.mean(delta)),
        "delta_psnr_median": float(np.median(delta)),
        "improved_count": int(np.sum(delta > 0.0)),
    }


def write_outputs(rows: list[EvaluationRow], args: argparse.Namespace, summary: dict[str, float | int]) -> None:
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else list(EvaluationRow.__annotations__))
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"summary": summary, "rows": [asdict(row) for row in rows]}, indent=2))


def add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("data", help="RealBlur root or custom paired dataset root.")
    parser.add_argument(
        "--dataset",
        choices=["realblur", "reloblur", "rsblur", "dpdd", "paired", "mixed"],
        default="realblur",
    )
    parser.add_argument("--subset", choices=["J", "R"], default="J")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--mix",
        action="append",
        choices=[
            "realblur",
            "realblur-j",
            "realblur-r",
            "reloblur",
            "rsblur",
            "rsblur-real",
            "rsblur-avg65",
            "rsblur-avg65-mask",
            "dpdd",
            "dpdd-combined",
            "dpdd-left",
            "dpdd-right",
        ],
        help="Dataset to include for --dataset mixed. May be passed more than once. Default: reloblur + rsblur.",
    )
    parser.add_argument("--rsblur-source", choices=["real", "avg65", "avg65_mask"], default="real")
    parser.add_argument("--dpdd-view", choices=["combined", "left", "right"], default="combined")
    parser.add_argument("--pairs-file", type=Path)
    parser.add_argument("--blur-dir", type=Path)
    parser.add_argument("--sharp-dir", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--classical", action="store_true", help="Use the deterministic fallback. Default when --weights is omitted.")
    parser.add_argument("--classical-amount", type=float, default=0.65)
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--crop-size", type=int, default=256, help="Center crop size for quick validation. Use 0 for full images.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-transfer", choices=["srgb", "linear"], default="srgb")
    parser.add_argument("--data-range", type=float, default=1.0)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--context", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-memory-mb", type=int, default=8192)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--reference-max-size", type=int, default=1024)
    parser.add_argument("--reference-correction-strength", type=float, default=0.75)
    parser.add_argument("--reference-strength-mix", type=float, default=0.70)
    parser.add_argument("--fullres-strength-mix", type=float, default=0.75)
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
    parser.add_argument("--csv", type=Path, default=Path("reports/realblur_psnr.csv"))
    parser.add_argument("--json", type=Path, default=Path("reports/realblur_psnr.json"))
    parser.add_argument("--quiet", action="store_true")


def evaluate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate PSNR on RealBlur or paired blur/sharp images.")
    add_evaluate_arguments(parser)
    args = parser.parse_args(argv)
    rows = evaluate_pairs(args)
    summary = summarize(rows)
    write_outputs(rows, args, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    evaluate_main()
