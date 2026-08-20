from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..color import as_float32_image, linear_to_srgb, srgb_to_linear
from ..presets import load_preset
from ..tile_inference import DeblurConfig, DeblurPipeline
from .contact_sheet import _content_crop_positions, _crop_positions


def _load_display_source(path: Path, max_side: int | None = None) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return as_float32_image(np.asarray(image))


def _to_display(image_linear: np.ndarray) -> Image.Image:
    srgb = linear_to_srgb(image_linear)
    uint8 = np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5
    return Image.fromarray(uint8.astype(np.uint8), mode="RGB")


def _diff_display(original_linear: np.ndarray, restored_linear: np.ndarray, scale: float) -> Image.Image:
    diff = np.abs(restored_linear - original_linear) * float(scale)
    uint8 = np.clip(diff, 0.0, 1.0) * 255.0 + 0.5
    return Image.fromarray(uint8.astype(np.uint8), mode="RGB")


def _label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    font = ImageFont.load_default()
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 4
    draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def _preview_config(config: DeblurConfig, args: argparse.Namespace, crop_size: int) -> DeblurConfig:
    return replace(
        config,
        device=args.device or config.device,
        tile_size=args.tile_size or min(crop_size, config.tile_size or crop_size),
        overlap=min(args.overlap, crop_size // 3),
        context=min(args.context, max(0, crop_size // 8)),
        input_transfer="linear",
        output_transfer="linear",
        use_reference=False,
        verbose=False,
        prefer_vips=False,
    )


def make_preset_compare(args: argparse.Namespace) -> None:
    source_srgb = _load_display_source(args.input, max_side=args.max_source_side)
    source_linear = srgb_to_linear(source_srgb)
    height, width = source_linear.shape[:2]
    crop_size = min(args.crop_size, width, height)

    if args.selection == "fixed":
        positions = _crop_positions(width, height, crop_size)[: args.max_crops]
    else:
        positions = _content_crop_positions(source_linear, crop_size, args.max_crops)

    presets: list[tuple[str, DeblurConfig, Path]] = []
    for name in args.preset:
        cfg, weights = load_preset(name)
        if weights is None:
            raise ValueError(f"preset has no checkpoint: {name}")
        presets.append((name, _preview_config(cfg, args, crop_size), weights))

    columns: list[tuple[str, DeblurConfig | None, Path | None, str]] = [("original", None, None, "image")]
    for name, cfg, weights in presets:
        columns.append((name, cfg, weights, "image"))
        if args.diagnostic:
            columns.append((f"{name} diff x{args.diff_scale:g}", cfg, weights, "diff"))

    header_h = 28
    gap = 8
    sheet_w = len(columns) * crop_size + (len(columns) + 1) * gap
    sheet_h = len(positions) * (crop_size + header_h) + (len(positions) + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for row_index, (position_label, x, y) in enumerate(positions):
        crop = np.ascontiguousarray(source_linear[y : y + crop_size, x : x + crop_size])
        outputs: dict[str, np.ndarray] = {"original": crop}
        for name, cfg, weights in presets:
            outputs[name] = DeblurPipeline(cfg).run_array(crop, weights=weights)

        top = gap + row_index * (crop_size + header_h + gap)
        for col_index, (label, _cfg, _weights, mode) in enumerate(columns):
            left = gap + col_index * (crop_size + gap)
            source_name = label.split(" diff ", 1)[0]
            if mode == "diff":
                tile = _diff_display(crop, outputs[source_name], args.diff_scale)
            else:
                tile = _to_display(outputs[label])
            sheet.paste(tile, (left, top + header_h))
            _label(draw, left + 4, top + 7, f"{position_label} / {label}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=args.quality)
    print(f"wrote {args.output}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare exact presets on selected crops.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preset", action="append", default=["stage15", "stage15-petal-natural"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--max-crops", type=int, default=3)
    parser.add_argument("--selection", choices=["content", "fixed"], default="content")
    parser.add_argument("--max-source-side", type=int)
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--diff-scale", type=float, default=12.0)
    parser.add_argument("--quality", type=int, default=95)
    return parser


def main(argv: list[str] | None = None) -> None:
    make_preset_compare(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
