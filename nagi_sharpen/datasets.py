from __future__ import annotations

import random
import re
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset

from .color import as_float32_image, decode_transfer
from .synthetic_blur import apply_random_blur

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImagePair:
    blur: Path
    sharp: Path


@dataclass(frozen=True)
class PairGroup:
    name: str
    pairs: list[ImagePair]


def image_files(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES]


def _resolve_path(root: Path, base: Path, token: str) -> Path | None:
    path = Path(token)
    if path.is_absolute():
        return path if path.exists() else None
    for candidate in (root / path, base / path):
        if candidate.exists():
            return candidate
    return None


def pairs_from_file(root: Path, pairs_file: Path) -> list[ImagePair]:
    pairs: list[ImagePair] = []
    for raw in pairs_file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            continue
        first = _resolve_path(root, pairs_file.parent, parts[0])
        second = _resolve_path(root, pairs_file.parent, parts[1])
        if first is not None and second is not None:
            first_key = first.as_posix().lower()
            second_key = second.as_posix().lower()
            if any(key in first_key for key in ("sharp", "gt", "ref")) and any(
                key in second_key for key in ("blur", "input")
            ):
                pairs.append(ImagePair(blur=second, sharp=first))
            else:
                pairs.append(ImagePair(blur=first, sharp=second))
    return pairs


def _pair_by_relative_name(blur_dir: Path, sharp_dir: Path) -> list[ImagePair]:
    sharp_by_rel = {path.relative_to(sharp_dir).as_posix(): path for path in image_files(sharp_dir)}
    sharp_by_name = {path.name: path for path in image_files(sharp_dir)}
    sharp_by_key = {_pair_key(path): path for path in image_files(sharp_dir)}
    pairs: list[ImagePair] = []
    for blur in image_files(blur_dir):
        rel = blur.relative_to(blur_dir).as_posix()
        sharp = sharp_by_rel.get(rel) or sharp_by_name.get(blur.name) or sharp_by_key.get(_pair_key(blur))
        if sharp is not None:
            pairs.append(ImagePair(blur=blur, sharp=sharp))
    return pairs


def _pair_by_sorted_order(blur_dir: Path, sharp_dir: Path) -> list[ImagePair]:
    blur_paths = sorted(image_files(blur_dir))
    sharp_paths = sorted(image_files(sharp_dir))
    if len(blur_paths) != len(sharp_paths):
        return []
    return [ImagePair(blur=blur, sharp=sharp) for blur, sharp in zip(blur_paths, sharp_paths)]


def _pair_key(path: Path) -> str:
    stem = path.stem.lower()
    stem = re.sub(r"^(blur|blurry|input|gt|sharp|target)[_-]?", "", stem)
    return stem


def find_realblur_pairs(root: str | Path, subset: str = "J", split: str = "train") -> list[ImagePair]:
    root = Path(root)
    subset = subset.upper()
    split = split.lower()

    list_names = [
        f"RealBlur_{subset}_{split}_list.txt",
        f"RealBlur-{subset}_{split}_list.txt",
        f"RealBlur_{subset}_{split}.txt",
        f"RealBlur-{subset}_{split}.txt",
    ]
    for name in list_names:
        for pairs_file in root.rglob(name):
            pairs = pairs_from_file(root, pairs_file)
            if pairs:
                return pairs

    blur_candidates = [
        f"RealBlur_{subset}",
        f"RealBlur-{subset}",
        f"RealBlur_{subset}_{split}",
        f"RealBlur-{subset}_{split}",
    ]
    sharp_candidates = [
        f"RealBlur-{subset}_ECC_IMCORR_centroid_itensity_ref",
        f"RealBlur-{subset}_BM3D_ECC_IMCORR_centroid_itensity_ref",
        f"RealBlur_{subset}_ECC_IMCORR_centroid_itensity_ref",
        f"RealBlur_{subset}_BM3D_ECC_IMCORR_centroid_itensity_ref",
        f"RealBlur-{subset}_sharp",
        f"RealBlur_{subset}_sharp",
        f"RealBlur-{subset}_gt",
        f"RealBlur_{subset}_gt",
    ]

    for blur_name in blur_candidates:
        blur_dirs = [path for path in root.rglob(blur_name) if path.is_dir()]
        for sharp_name in sharp_candidates:
            sharp_dirs = [path for path in root.rglob(sharp_name) if path.is_dir()]
            for blur_dir in blur_dirs:
                for sharp_dir in sharp_dirs:
                    pairs = _pair_by_relative_name(blur_dir, sharp_dir)
                    if pairs:
                        return pairs

    container_candidates = sharp_candidates + blur_candidates
    for container_name in container_candidates:
        for container in (path for path in root.rglob(container_name) if path.is_dir()):
            pairs: list[ImagePair] = []
            for blur_dir in (path for path in container.rglob("blur") if path.is_dir()):
                gt_dir = blur_dir.parent / "gt"
                if gt_dir.is_dir():
                    pairs.extend(_pair_by_relative_name(blur_dir, gt_dir))
            if pairs:
                return pairs

    raise ValueError(
        f"RealBlur pairs were not found under {root}. "
        "Pass --pairs-file, or use --blur-dir and --sharp-dir for a custom layout."
    )


def find_custom_pairs(blur_dir: str | Path, sharp_dir: str | Path) -> list[ImagePair]:
    pairs = _pair_by_relative_name(Path(blur_dir), Path(sharp_dir))
    if not pairs:
        raise ValueError(f"no matching image pairs found in {blur_dir} and {sharp_dir}")
    return pairs


def find_reloblur_pairs(root: str | Path) -> list[ImagePair]:
    root = Path(root)
    pairs: list[ImagePair] = []
    for blur in sorted(root.rglob("*_blur.*")):
        sharp = blur.with_name(blur.name.replace("_blur.", "_sharp."))
        if sharp.exists() and sharp.suffix.lower() in IMAGE_SUFFIXES:
            pairs.append(ImagePair(blur=blur, sharp=sharp))
    if not pairs:
        raise ValueError(f"ReLoBlur pairs were not found under {root}")
    return pairs


def find_rsblur_pairs(root: str | Path, blur_source: str = "real") -> list[ImagePair]:
    root = Path(root)
    blur_names = {
        "real": ("real_blur", "real_blur.png"),
        "avg65": ("avg65_img", "avg_blur.png"),
        "avg65_mask": ("avg65_mask_100", "avg_blur.png"),
    }
    if blur_source not in blur_names:
        raise ValueError(f"unknown RSBlur source: {blur_source}")
    blur_dir_name, blur_file_name = blur_names[blur_source]

    pairs: list[ImagePair] = []
    for sharp in sorted(root.rglob("gt/gt_sharp.*")):
        sample_dir = sharp.parent.parent
        blur = sample_dir / blur_dir_name / blur_file_name
        if blur.exists():
            pairs.append(ImagePair(blur=blur, sharp=sharp))
    if not pairs:
        raise ValueError(f"RSBlur pairs were not found under {root} with source={blur_source}")
    return pairs


def _view_suffix(view: str) -> str:
    normalized = view.lower().strip()
    if normalized in {"combined", "center", "c"}:
        return "c"
    if normalized in {"left", "l"}:
        return "l"
    if normalized in {"right", "r"}:
        return "r"
    raise ValueError(f"unknown DPDD view: {view}")


def _split_aliases(split: str) -> tuple[str, ...]:
    normalized = split.lower().strip()
    aliases = {
        "train": ("train", "training"),
        "val": ("val", "valid", "validation"),
        "valid": ("val", "valid", "validation"),
        "validation": ("val", "valid", "validation"),
        "test": ("test", "testing"),
    }
    return aliases.get(normalized, (normalized,))


def _find_child_dir(parent: Path, names: tuple[str, ...]) -> Path | None:
    lowered = {name.lower() for name in names}
    for child in parent.iterdir() if parent.is_dir() else ():
        if child.is_dir() and child.name.lower() in lowered:
            return child
    return None


def _dpdd_container_score(path: Path, split_names: tuple[str, ...], suffix: str) -> int:
    name = path.name.lower()
    score = 0
    if name in split_names:
        score += 1
    if name in {f"{split}_{suffix}" for split in split_names}:
        score += 3
    if suffix == "c" and name in {"combined", "center"}:
        score += 2
    if suffix == "l" and name == "left":
        score += 2
    if suffix == "r" and name == "right":
        score += 2
    return score


def find_dpdd_pairs(root: str | Path, split: str = "train", view: str = "combined") -> list[ImagePair]:
    root = Path(root)
    split_names = _split_aliases(split)
    suffix = _view_suffix(view)
    source_names = ("source", "blur", "blurry", "input")
    target_names = ("target", "sharp", "gt", "aif", "all_in_focus", "all-in-focus")

    candidates: list[Path] = []
    for split_name in split_names:
        candidates.extend(
            [
                root / split_name,
                root / f"{split_name}_{suffix}",
                root / suffix / split_name,
                root / view.lower() / split_name,
            ]
        )
    candidates.append(root)

    seen: set[Path] = set()
    ordered_candidates: list[Path] = []
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and candidate not in seen:
            ordered_candidates.append(candidate)
            seen.add(candidate)

    for container in ordered_candidates:
        source_dir = _find_child_dir(container, source_names)
        target_dir = _find_child_dir(container, target_names)
        if source_dir is not None and target_dir is not None:
            pairs = _pair_by_relative_name(source_dir, target_dir)
            if not pairs:
                pairs = _pair_by_sorted_order(source_dir, target_dir)
            if pairs:
                return pairs

    scored_parents: list[tuple[int, Path]] = []
    for source_dir in (path for path in root.rglob("*") if path.is_dir() and path.name.lower() in source_names):
        parent = source_dir.parent
        target_dir = _find_child_dir(parent, target_names)
        if target_dir is None:
            continue
        parent_parts = {part.lower() for part in parent.parts}
        score = _dpdd_container_score(parent, split_names, suffix)
        if parent_parts.intersection(split_names):
            score += 1
        if f"{next(iter(split_names))}_{suffix}" in parent_parts:
            score += 2
        if score > 0:
            scored_parents.append((score, parent))

    for _, parent in sorted(scored_parents, key=lambda item: item[0], reverse=True):
        source_dir = _find_child_dir(parent, source_names)
        target_dir = _find_child_dir(parent, target_names)
        if source_dir is None or target_dir is None:
            continue
        pairs = _pair_by_relative_name(source_dir, target_dir)
        if not pairs:
            pairs = _pair_by_sorted_order(source_dir, target_dir)
        if pairs:
            return pairs

    raise ValueError(
        f"DPDD pairs were not found under {root} for split={split!r}, view={view!r}. "
        "Expected source/target folders such as train/source + train/target "
        "or train_c/source + train_c/target."
    )


def _first_existing_dir(root: Path, names: tuple[str, ...]) -> Path:
    candidates = [root / name for name in names]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    if root.name.lower() in {name.lower() for name in names}:
        return root
    return candidates[0]


def find_mixed_pair_groups(
    root: str | Path,
    mixes: list[str],
    realblur_subset: str = "J",
    realblur_split: str = "train",
    rsblur_blur_source: str = "real",
) -> list[PairGroup]:
    root = Path(root)
    groups: list[PairGroup] = []
    for raw_name in mixes:
        name = raw_name.lower().strip()
        if not name:
            continue
        if name in {"realblur", "realblur-j", "realblur-r"}:
            subset = "R" if name.endswith("-r") else realblur_subset
            realblur_root = _first_existing_dir(root, ("RealBlur", "realblur"))
            pairs = find_realblur_pairs(realblur_root, subset=subset, split=realblur_split)
            groups.append(PairGroup(name=f"realblur-{subset.lower()}", pairs=pairs))
        elif name == "reloblur":
            reloblur_root = _first_existing_dir(root, ("ReLoBlur", "reloblur"))
            groups.append(PairGroup(name="reloblur", pairs=find_reloblur_pairs(reloblur_root)))
        elif name in {"rsblur", "rsblur-real", "rsblur-avg65", "rsblur-avg65-mask"}:
            source = rsblur_blur_source
            if name == "rsblur-avg65":
                source = "avg65"
            elif name == "rsblur-avg65-mask":
                source = "avg65_mask"
            rsblur_root = _first_existing_dir(root, ("RSBlur", "rsblur"))
            groups.append(PairGroup(name=f"rsblur-{source}", pairs=find_rsblur_pairs(rsblur_root, source)))
        elif name in {"dpdd", "dpdd-combined", "dpdd-left", "dpdd-right"}:
            view = "combined"
            if name == "dpdd-left":
                view = "left"
            elif name == "dpdd-right":
                view = "right"
            dpdd_root = _first_existing_dir(root, ("DPDD", "dpdd", "DPDD_hf", "dpdd_hf"))
            groups.append(PairGroup(name=f"dpdd-{view}", pairs=find_dpdd_pairs(dpdd_root, split=realblur_split, view=view)))
        else:
            raise ValueError(f"unknown mixed dataset name: {raw_name}")
    if not groups:
        raise ValueError("no dataset groups were selected")
    return groups


def _load_rgb(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _resize_pair(blur: Image.Image, sharp: Image.Image, crop_size: int) -> tuple[Image.Image, Image.Image]:
    width = min(blur.width, sharp.width)
    height = min(blur.height, sharp.height)
    if blur.size != (width, height):
        blur = blur.resize((width, height), Image.Resampling.BICUBIC)
    if sharp.size != (width, height):
        sharp = sharp.resize((width, height), Image.Resampling.BICUBIC)

    min_side = min(width, height)
    if min_side >= crop_size:
        return blur, sharp

    scale = crop_size / min_side
    new_size = (round(width * scale), round(height * scale))
    return (
        blur.resize(new_size, Image.Resampling.BICUBIC),
        sharp.resize(new_size, Image.Resampling.BICUBIC),
    )


def _paired_random_crop(blur: Image.Image, sharp: Image.Image, crop_size: int) -> tuple[Image.Image, Image.Image]:
    blur, sharp = _resize_pair(blur, sharp, crop_size)
    width, height = blur.size
    x = random.randint(0, width - crop_size)
    y = random.randint(0, height - crop_size)
    box = (x, y, x + crop_size, y + crop_size)
    blur_crop = blur.crop(box)
    sharp_crop = sharp.crop(box)
    if random.random() < 0.5:
        blur_crop = blur_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        blur_crop = blur_crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return blur_crop, sharp_crop


def _to_tensor(image: Image.Image | np.ndarray, transfer: str) -> torch.Tensor:
    arr = decode_transfer(as_float32_image(np.asarray(image)), transfer)
    return torch.from_numpy(arr).permute(2, 0, 1).float()


def _disk_blur(image: Image.Image, radius: float) -> Image.Image:
    try:
        import cv2
    except Exception:
        return image.filter(ImageFilter.GaussianBlur(radius=radius))

    radius_i = max(1, int(round(radius)))
    size = radius_i * 2 + 1
    yy, xx = np.mgrid[-radius_i : radius_i + 1, -radius_i : radius_i + 1]
    kernel = ((xx * xx + yy * yy) <= radius_i * radius_i).astype(np.float32)
    kernel /= max(float(kernel.sum()), 1e-6)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    blurred = cv2.filter2D(arr, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return Image.fromarray(np.clip(blurred * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")


def _low_frequency_mask(width: int, height: int, grid_min: int = 3, grid_max: int = 8) -> np.ndarray:
    grid_w = random.randint(grid_min, grid_max)
    grid_h = random.randint(grid_min, grid_max)
    coarse = np.random.rand(grid_h, grid_w).astype(np.float32)
    coarse_image = Image.fromarray(np.uint8(np.clip(coarse * 255.0, 0, 255)), mode="L")
    resized = coarse_image.resize((width, height), Image.Resampling.BICUBIC)
    mask = np.asarray(resized, dtype=np.float32) / 255.0
    mask = mask * random.uniform(0.65, 1.35) + random.uniform(-0.20, 0.20)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _smooth_partial_mask(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    mode = random.choice(("ellipse", "band", "gradient"))
    if mode == "ellipse":
        cx = random.uniform(0.10, 0.90) * width
        cy = random.uniform(0.10, 0.90) * height
        rx = random.uniform(0.22, 0.62) * width
        ry = random.uniform(0.22, 0.62) * height
        dist = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
        softness = random.uniform(0.08, 0.22)
        logits = np.clip((dist - 1.0) / softness, -60.0, 60.0)
        mask = 1.0 / (1.0 + np.exp(logits))
    elif mode == "band":
        angle = random.uniform(0.0, math.pi)
        center = random.uniform(-0.25, 0.25) * max(width, height)
        coord = (xx - width * 0.5) * math.cos(angle) + (yy - height * 0.5) * math.sin(angle)
        width_band = random.uniform(0.18, 0.48) * max(width, height)
        softness = random.uniform(0.06, 0.18) * max(width, height)
        logits = np.clip((np.abs(coord - center) - width_band) / max(softness, 1.0), -60.0, 60.0)
        mask = 1.0 / (1.0 + np.exp(logits))
    else:
        angle = random.uniform(0.0, math.pi)
        coord = (xx - width * 0.5) * math.cos(angle) + (yy - height * 0.5) * math.sin(angle)
        coord = coord / max(np.max(np.abs(coord)), 1.0)
        mask = np.clip((coord + random.uniform(0.15, 0.55)) / random.uniform(0.55, 0.95), 0.0, 1.0)

    if random.random() < 0.5:
        mask = 1.0 - mask
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def _apply_realistic_defocus(sharp: Image.Image, radius: float, partial_prob: float) -> Image.Image:
    small_radius = max(0.3, radius * random.uniform(0.25, 0.65))
    large_radius = max(small_radius + 0.2, radius * random.uniform(0.85, 1.45))
    if random.random() < 0.55:
        small_blur = sharp.filter(ImageFilter.GaussianBlur(radius=small_radius))
        large_blur = _disk_blur(sharp, large_radius)
    else:
        small_blur = _disk_blur(sharp, small_radius)
        large_blur = sharp.filter(ImageFilter.GaussianBlur(radius=large_radius))

    sharp_np = np.asarray(sharp, dtype=np.float32)
    small_np = np.asarray(small_blur, dtype=np.float32)
    large_np = np.asarray(large_blur, dtype=np.float32)

    if random.random() < float(partial_prob):
        depth_mask = _smooth_partial_mask(sharp.width, sharp.height)
    else:
        depth_mask = np.ones((sharp.height, sharp.width), dtype=np.float32)

    depth_mask = np.clip(depth_mask * random.uniform(0.75, 1.25) + _low_frequency_mask(sharp.width, sharp.height) * 0.35, 0.0, 1.0)
    mid = random.uniform(0.35, 0.70)
    small_weight = np.clip(depth_mask / max(mid, 1e-3), 0.0, 1.0)
    large_weight = np.clip((depth_mask - mid) / max(1.0 - mid, 1e-3), 0.0, 1.0)
    small_weight = small_weight[..., None]
    large_weight = large_weight[..., None]
    mixed = sharp_np * (1.0 - small_weight) + small_np * small_weight
    mixed = mixed * (1.0 - large_weight) + large_np * large_weight

    if random.random() < 0.45:
        channel = random.randrange(3)
        channel_radius = max(0.3, large_radius * random.uniform(0.75, 1.25))
        channel_blur = np.asarray(sharp.filter(ImageFilter.GaussianBlur(radius=channel_radius)), dtype=np.float32)
        ca_amount = random.uniform(0.08, 0.22)
        mixed[..., channel] = mixed[..., channel] * (1.0 - ca_amount) + channel_blur[..., channel] * ca_amount

    if random.random() < 0.55:
        noise_scale = random.uniform(0.20, 0.85)
        mixed = mixed + np.random.normal(0.0, noise_scale, mixed.shape).astype(np.float32)

    return Image.fromarray(np.clip(mixed + 0.5, 0, 255).astype(np.uint8), mode="RGB")


def _apply_synthetic_defocus(
    sharp: Image.Image,
    *,
    min_radius: float,
    max_radius: float,
    mode: str,
    partial_prob: float,
) -> Image.Image:
    radius = random.uniform(float(min_radius), float(max_radius))
    selected = mode
    if selected == "realistic":
        return _apply_realistic_defocus(sharp, radius, partial_prob)
    if selected == "mixed":
        selected = random.choice(("gaussian", "disk"))
    if selected == "disk":
        blurred = _disk_blur(sharp, radius)
    else:
        blurred = sharp.filter(ImageFilter.GaussianBlur(radius=radius))

    if random.random() >= float(partial_prob):
        return blurred

    sharp_np = np.asarray(sharp, dtype=np.float32)
    blur_np = np.asarray(blurred, dtype=np.float32)
    mask = _smooth_partial_mask(sharp.width, sharp.height)[..., None]
    mixed = sharp_np * (1.0 - mask) + blur_np * mask
    return Image.fromarray(np.clip(mixed + 0.5, 0, 255).astype(np.uint8), mode="RGB")


class SyntheticBlurDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        root: str | Path,
        crop_size: int,
        steps_per_epoch: int,
        source_transfer: str = "srgb",
        identity_prob: float = 0.0,
        motion_prob: float = 0.65,
        motion_min_length: int = 5,
        motion_max_length: int = 31,
        gaussian_max_sigma: float = 3.0,
    ):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.source_transfer = source_transfer
        self.identity_prob = float(identity_prob)
        self.motion_prob = float(motion_prob)
        self.motion_min_length = int(motion_min_length)
        self.motion_max_length = int(motion_max_length)
        self.gaussian_max_sigma = float(gaussian_max_sigma)
        self.paths = image_files(self.root)
        if not self.paths:
            raise ValueError(f"no training images found under {self.root}")

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        sharp = _load_rgb(random.choice(self.paths))
        sharp, _ = _resize_pair(sharp, sharp, self.crop_size)
        width, height = sharp.size
        x = random.randint(0, width - self.crop_size)
        y = random.randint(0, height - self.crop_size)
        sharp_crop = sharp.crop((x, y, x + self.crop_size, y + self.crop_size))
        if random.random() < 0.5:
            sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        sharp_np = np.asarray(sharp_crop, dtype=np.uint8)
        if random.random() < self.identity_prob:
            blur_np = sharp_np
        else:
            blur_np = apply_random_blur(
                sharp_np,
                motion_prob=self.motion_prob,
                motion_min_length=self.motion_min_length,
                motion_max_length=self.motion_max_length,
                gaussian_max_sigma=self.gaussian_max_sigma,
            )
        return _to_tensor(blur_np, self.source_transfer), _to_tensor(sharp_np, self.source_transfer)


def _detail_score(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    gx = gray[:, 1:] - gray[:, :-1]
    gy = gray[1:, :] - gray[:-1, :]
    return float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)) + np.var(gray) * 0.25)


class ImageFolderDefocusDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Self-supervised defocus data from unpaired photos.

    The target crop is selected from relatively detailed regions of the input
    photos, then synthetic defocus is applied to create the model input.
    """

    def __init__(
        self,
        root: str | Path,
        crop_size: int,
        steps_per_epoch: int,
        source_transfer: str = "srgb",
        identity_prob: float = 0.0,
        synthetic_defocus_min_radius: float = 1.0,
        synthetic_defocus_max_radius: float = 4.0,
        synthetic_defocus_mode: str = "realistic",
        synthetic_defocus_partial_prob: float = 0.85,
        candidate_crops: int = 8,
    ):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.source_transfer = source_transfer
        self.identity_prob = float(identity_prob)
        self.synthetic_defocus_min_radius = float(synthetic_defocus_min_radius)
        self.synthetic_defocus_max_radius = float(synthetic_defocus_max_radius)
        self.synthetic_defocus_mode = synthetic_defocus_mode
        self.synthetic_defocus_partial_prob = float(synthetic_defocus_partial_prob)
        self.candidate_crops = max(1, int(candidate_crops))
        self.paths = image_files(self.root)
        if not self.paths:
            raise ValueError(f"no training images found under {self.root}")

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = _load_rgb(random.choice(self.paths))
        image, _ = _resize_pair(image, image, self.crop_size)
        width, height = image.size
        best_crop: Image.Image | None = None
        best_score = -float("inf")
        for _ in range(self.candidate_crops):
            x = random.randint(0, width - self.crop_size)
            y = random.randint(0, height - self.crop_size)
            crop = image.crop((x, y, x + self.crop_size, y + self.crop_size))
            score = _detail_score(crop)
            if score > best_score:
                best_score = score
                best_crop = crop

        sharp_crop = best_crop if best_crop is not None else image.crop((0, 0, self.crop_size, self.crop_size))
        if random.random() < 0.5:
            sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            sharp_crop = sharp_crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if random.random() < self.identity_prob:
            blur_crop = sharp_crop
        else:
            blur_crop = _apply_synthetic_defocus(
                sharp_crop,
                min_radius=self.synthetic_defocus_min_radius,
                max_radius=self.synthetic_defocus_max_radius,
                mode=self.synthetic_defocus_mode,
                partial_prob=self.synthetic_defocus_partial_prob,
            )
        return _to_tensor(blur_crop, self.source_transfer), _to_tensor(sharp_crop, self.source_transfer)


class PairedBlurDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        pairs: list[ImagePair],
        crop_size: int,
        steps_per_epoch: int,
        source_transfer: str = "srgb",
        identity_prob: float = 0.0,
        synthetic_defocus_prob: float = 0.0,
        synthetic_defocus_min_radius: float = 1.0,
        synthetic_defocus_max_radius: float = 4.0,
        synthetic_defocus_mode: str = "gaussian",
        synthetic_defocus_partial_prob: float = 0.0,
    ):
        if not pairs:
            raise ValueError("no paired images were provided")
        self.pairs = pairs
        self.crop_size = int(crop_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.source_transfer = source_transfer
        self.identity_prob = float(identity_prob)
        self.synthetic_defocus_prob = float(synthetic_defocus_prob)
        self.synthetic_defocus_min_radius = float(synthetic_defocus_min_radius)
        self.synthetic_defocus_max_radius = float(synthetic_defocus_max_radius)
        self.synthetic_defocus_mode = synthetic_defocus_mode
        self.synthetic_defocus_partial_prob = float(synthetic_defocus_partial_prob)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = random.choice(self.pairs)
        blur = _load_rgb(pair.blur)
        sharp = _load_rgb(pair.sharp)
        blur_crop, sharp_crop = _paired_random_crop(blur, sharp, self.crop_size)
        if random.random() < self.identity_prob:
            blur_crop = sharp_crop
        elif random.random() < self.synthetic_defocus_prob:
            blur_crop = _apply_synthetic_defocus(
                sharp_crop,
                min_radius=self.synthetic_defocus_min_radius,
                max_radius=self.synthetic_defocus_max_radius,
                mode=self.synthetic_defocus_mode,
                partial_prob=self.synthetic_defocus_partial_prob,
            )
        return _to_tensor(blur_crop, self.source_transfer), _to_tensor(sharp_crop, self.source_transfer)


class MixedPairedBlurDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        groups: list[PairGroup],
        crop_size: int,
        steps_per_epoch: int,
        source_transfer: str = "srgb",
        identity_prob: float = 0.0,
        synthetic_defocus_prob: float = 0.0,
        synthetic_defocus_min_radius: float = 1.0,
        synthetic_defocus_max_radius: float = 4.0,
        synthetic_defocus_mode: str = "gaussian",
        synthetic_defocus_partial_prob: float = 0.0,
    ):
        self.datasets = [
            PairedBlurDataset(
                group.pairs,
                crop_size,
                steps_per_epoch=1,
                source_transfer=source_transfer,
                identity_prob=identity_prob,
                synthetic_defocus_prob=synthetic_defocus_prob,
                synthetic_defocus_min_radius=synthetic_defocus_min_radius,
                synthetic_defocus_max_radius=synthetic_defocus_max_radius,
                synthetic_defocus_mode=synthetic_defocus_mode,
                synthetic_defocus_partial_prob=synthetic_defocus_partial_prob,
            )
            for group in groups
        ]
        if not self.datasets:
            raise ValueError("no paired dataset groups were provided")
        self.groups = groups
        self.steps_per_epoch = int(steps_per_epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, _: int) -> tuple[torch.Tensor, torch.Tensor]:
        return random.choice(self.datasets)[0]
