from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from PIL import Image, ImageOps

from .color import as_float32_image, decode_transfer
from .datasets import (
    ImagePair,
    ImageFolderDefocusDataset,
    MixedPairedBlurDataset,
    PairedBlurDataset,
    SyntheticBlurDataset,
    find_custom_pairs,
    find_dpdd_pairs,
    find_mixed_pair_groups,
    find_realblur_pairs,
    find_reloblur_pairs,
    find_rsblur_pairs,
    pairs_from_file,
    _apply_synthetic_defocus,
)
from .models import create_model, load_checkpoint, save_checkpoint


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps * eps).mean()


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()


def laplacian_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kernel = pred.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    kernel = kernel.view(1, 1, 3, 3).repeat(pred.shape[1], 1, 1, 1)
    pred_lap = torch.nn.functional.conv2d(pred, kernel, padding=1, groups=pred.shape[1])
    target_lap = torch.nn.functional.conv2d(target, kernel, padding=1, groups=target.shape[1])
    return (pred_lap - target_lap).abs().mean()


def high_frequency_loss(pred: torch.Tensor, target: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    padding = kernel_size // 2
    pred_low = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(pred, (padding, padding, padding, padding), mode="reflect"),
        kernel_size=kernel_size,
        stride=1,
    )
    target_low = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(target, (padding, padding, padding, padding), mode="reflect"),
        kernel_size=kernel_size,
        stride=1,
    )
    return (pred - pred_low - (target - target_low)).abs().mean()


def _tensor_luma(image: torch.Tensor) -> torch.Tensor:
    weights = image.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    return torch.sum(image * weights, dim=1, keepdim=True)


def _gradient_magnitude(luma: torch.Tensor) -> torch.Tensor:
    dx = torch.nn.functional.pad(luma[..., :, 1:] - luma[..., :, :-1], (0, 1, 0, 0))
    dy = torch.nn.functional.pad(luma[..., 1:, :] - luma[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-12)


def soft_defocus_edge_mask(blurred: torch.Tensor, target: torch.Tensor, kernel_size: int = 13) -> torch.Tensor:
    padding = kernel_size // 2
    blurred_luma = _tensor_luma(blurred)
    target_luma = _tensor_luma(target)
    blurred_low = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(blurred_luma, (padding, padding, padding, padding), mode="reflect"),
        kernel_size=kernel_size,
        stride=1,
    )
    broad_edge = _gradient_magnitude(blurred_low)
    fine_edge = _gradient_magnitude(target_luma)
    broad_scale = broad_edge.mean(dim=(2, 3), keepdim=True) + broad_edge.std(dim=(2, 3), keepdim=True) + 1e-6
    fine_scale = fine_edge.mean(dim=(2, 3), keepdim=True) + fine_edge.std(dim=(2, 3), keepdim=True) + 1e-6
    broad = torch.clamp(broad_edge / broad_scale, 0.0, 1.0)
    fine = torch.clamp(fine_edge / fine_scale, 0.0, 1.0)
    return torch.clamp(broad * (1.0 - fine * 0.65), 0.0, 1.0).detach()


def dark_halo_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    blurred: torch.Tensor,
    margin: float = 0.01,
    mask_kernel_size: int = 13,
) -> torch.Tensor:
    mask = soft_defocus_edge_mask(blurred, target, kernel_size=mask_kernel_size)
    excess_darken = torch.relu(_tensor_luma(target) - _tensor_luma(pred) - float(margin))
    return (excess_darken * mask).mean()


def soft_edge_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    blurred: torch.Tensor,
    margin: float = 0.015,
    mask_kernel_size: int = 13,
) -> torch.Tensor:
    mask = soft_defocus_edge_mask(blurred, target, kernel_size=mask_kernel_size)
    pred_edge = _gradient_magnitude(_tensor_luma(pred))
    target_edge = _gradient_magnitude(_tensor_luma(target))
    excess_edge = torch.relu(pred_edge - target_edge - float(margin))
    return (excess_edge * mask).mean()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0, kernel_size: int = 7) -> torch.Tensor:
    padding = kernel_size // 2
    pred_pad = torch.nn.functional.pad(pred, (padding, padding, padding, padding), mode="reflect")
    target_pad = torch.nn.functional.pad(target, (padding, padding, padding, padding), mode="reflect")
    mu_pred = torch.nn.functional.avg_pool2d(pred_pad, kernel_size=kernel_size, stride=1)
    mu_target = torch.nn.functional.avg_pool2d(target_pad, kernel_size=kernel_size, stride=1)
    pred_sq = torch.nn.functional.avg_pool2d(pred_pad * pred_pad, kernel_size=kernel_size, stride=1)
    target_sq = torch.nn.functional.avg_pool2d(target_pad * target_pad, kernel_size=kernel_size, stride=1)
    cross = torch.nn.functional.avg_pool2d(pred_pad * target_pad, kernel_size=kernel_size, stride=1)
    sigma_pred = pred_sq - mu_pred * mu_pred
    sigma_target = target_sq - mu_target * mu_target
    sigma_cross = cross - mu_pred * mu_target

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mu_pred * mu_target + c1) * (2.0 * sigma_cross + c2)
    denominator = (mu_pred * mu_pred + mu_target * mu_target + c1) * (sigma_pred + sigma_target + c2)
    ssim = numerator / torch.clamp(denominator, min=1e-8)
    return torch.clamp((1.0 - ssim) * 0.5, 0.0, 1.0).mean()


def pick_train_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_paired_dataset(
    dataset_name: str,
    root: str | Path,
    *,
    subset: str = "J",
    split: str = "train",
    dpdd_view: str = "combined",
    rsblur_source: str = "real",
    pairs_file: Path | None = None,
    blur_dir: Path | None = None,
    sharp_dir: Path | None = None,
) -> list[ImagePair]:
    root_path = Path(root)
    if pairs_file:
        return pairs_from_file(root_path, pairs_file)
    if blur_dir and sharp_dir:
        return find_custom_pairs(blur_dir, sharp_dir)
    if dataset_name == "reloblur":
        return find_reloblur_pairs(root_path)
    if dataset_name == "rsblur":
        return find_rsblur_pairs(root_path, blur_source=rsblur_source)
    if dataset_name == "dpdd":
        return find_dpdd_pairs(root_path, split=split, view=dpdd_view)
    if dataset_name in {"realblur", "paired"}:
        if dataset_name == "paired":
            raise ValueError("--dataset paired requires --pairs-file or --blur-dir + --sharp-dir")
        return find_realblur_pairs(root_path, subset=subset, split=split)
    raise ValueError(f"validation is only supported for paired datasets, got {dataset_name!r}")


def _load_rgb(path: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _center_crop_pair(blur: Image.Image, sharp: Image.Image, crop_size: int) -> tuple[Image.Image, Image.Image]:
    width = min(blur.width, sharp.width)
    height = min(blur.height, sharp.height)
    if blur.size != (width, height):
        blur = blur.resize((width, height), Image.Resampling.BICUBIC)
    if sharp.size != (width, height):
        sharp = sharp.resize((width, height), Image.Resampling.BICUBIC)
    if min(width, height) < crop_size:
        scale = crop_size / min(width, height)
        new_size = (round(width * scale), round(height * scale))
        blur = blur.resize(new_size, Image.Resampling.BICUBIC)
        sharp = sharp.resize(new_size, Image.Resampling.BICUBIC)
        width, height = new_size
    x = max(0, (width - crop_size) // 2)
    y = max(0, (height - crop_size) // 2)
    box = (x, y, x + crop_size, y + crop_size)
    return blur.crop(box), sharp.crop(box)


def _image_to_tensor(image: Image.Image, transfer: str, device: torch.device) -> torch.Tensor:
    arr = decode_transfer(as_float32_image(np.asarray(image)), transfer)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(device)


def _tensor_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    mse = float(torch.mean((pred - target) ** 2).detach().cpu())
    if mse <= 0.0:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def evaluate_pairs_direct(
    model: nn.Module,
    pairs: list[ImagePair],
    *,
    device: torch.device,
    crop_size: int,
    max_images: int,
    source_transfer: str,
) -> dict[str, float]:
    if max_images > 0 and len(pairs) > max_images:
        if max_images == 1:
            selected = [pairs[len(pairs) // 2]]
        else:
            indices = np.linspace(0, len(pairs) - 1, max_images).round().astype(int)
            selected = [pairs[int(index)] for index in indices]
    else:
        selected = pairs

    baseline_scores: list[float] = []
    deblur_scores: list[float] = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for pair in selected:
            blur_image, sharp_image = _center_crop_pair(_load_rgb(pair.blur), _load_rgb(pair.sharp), crop_size)
            blurred = _image_to_tensor(blur_image, source_transfer, device)
            sharp = _image_to_tensor(sharp_image, source_transfer, device)
            pred = model(blurred)
            baseline_scores.append(_tensor_psnr(blurred, sharp))
            deblur_scores.append(_tensor_psnr(pred, sharp))
    if was_training:
        model.train()

    baseline = float(np.mean(baseline_scores)) if baseline_scores else float("nan")
    deblur = float(np.mean(deblur_scores)) if deblur_scores else float("nan")
    return {
        "count": float(len(selected)),
        "baseline_psnr": baseline,
        "deblur_psnr": deblur,
        "delta_psnr": deblur - baseline,
    }


def evaluate_synthetic_defocus_direct(
    model: nn.Module,
    pairs: list[ImagePair],
    *,
    device: torch.device,
    crop_size: int,
    max_images: int,
    source_transfer: str,
    radius: float,
    mode: str,
    partial_prob: float,
    seed: int,
) -> dict[str, float]:
    if max_images > 0 and len(pairs) > max_images:
        if max_images == 1:
            selected = [pairs[len(pairs) // 2]]
        else:
            indices = np.linspace(0, len(pairs) - 1, max_images).round().astype(int)
            selected = [pairs[int(index)] for index in indices]
    else:
        selected = pairs

    random_state = random.getstate()
    numpy_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    baseline_scores: list[float] = []
    deblur_scores: list[float] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for pair in selected:
                _, sharp_image = _center_crop_pair(_load_rgb(pair.sharp), _load_rgb(pair.sharp), crop_size)
                blurred_image = _apply_synthetic_defocus(
                    sharp_image,
                    min_radius=radius,
                    max_radius=radius,
                    mode=mode,
                    partial_prob=partial_prob,
                )
                blurred = _image_to_tensor(blurred_image, source_transfer, device)
                sharp = _image_to_tensor(sharp_image, source_transfer, device)
                pred = model(blurred)
                baseline_scores.append(_tensor_psnr(blurred, sharp))
                deblur_scores.append(_tensor_psnr(pred, sharp))
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        if was_training:
            model.train()

    baseline = float(np.mean(baseline_scores)) if baseline_scores else float("nan")
    deblur = float(np.mean(deblur_scores)) if deblur_scores else float("nan")
    return {
        "count": float(len(selected)),
        "baseline_psnr": baseline,
        "deblur_psnr": deblur,
        "delta_psnr": deblur - baseline,
    }


def validation_selection_score(
    primary_delta: float,
    paired_delta: float | None = None,
    paired_guard_weight: float = 0.0,
    paired_guard_min_delta: float = 0.0,
) -> float:
    score = float(primary_delta)
    if paired_delta is not None and paired_guard_weight > 0.0:
        regression = max(0.0, float(paired_guard_min_delta) - float(paired_delta))
        score -= float(paired_guard_weight) * regression
    return score


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "data",
        help="Dataset root. For --dataset synthetic or sample-defocus, this is a folder of photos.",
    )
    parser.add_argument("output", help="Checkpoint path to write.")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "sample-defocus", "realblur", "reloblur", "rsblur", "dpdd", "paired", "mixed"],
        default="synthetic",
    )
    parser.add_argument("--subset", choices=["J", "R"], default="J", help="RealBlur subset.")
    parser.add_argument("--split", default="train", help="RealBlur split name.")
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
    parser.add_argument(
        "--dpdd-view",
        choices=["combined", "left", "right"],
        default="combined",
        help="DPDD dual-pixel view to use. combined is the standard defocus-deblurring input.",
    )
    parser.add_argument(
        "--rsblur-source",
        choices=["real", "avg65", "avg65_mask"],
        default="real",
        help="RSBlur blurry input source.",
    )
    parser.add_argument("--pairs-file", type=Path, help="Text file with blur/sharp path pairs.")
    parser.add_argument("--blur-dir", type=Path, help="Custom paired dataset blurry-image directory.")
    parser.add_argument("--sharp-dir", type=Path, help="Custom paired dataset sharp-image directory.")
    parser.add_argument(
        "--source-transfer",
        choices=["srgb", "linear"],
        default="srgb",
        help="Transfer function of training image files before converting to the model's linear working data.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument(
        "--identity-prob",
        type=float,
        default=0.0,
        help="Probability of training a sharp->sharp crop, useful for suppressing edge artifacts on already sharp regions.",
    )
    parser.add_argument(
        "--synthetic-defocus-prob",
        type=float,
        default=0.0,
        help="For paired datasets, probability of replacing the real blurry crop with a Gaussian-defocused sharp crop.",
    )
    parser.add_argument("--synthetic-defocus-min-radius", type=float, default=1.0)
    parser.add_argument("--synthetic-defocus-max-radius", type=float, default=4.0)
    parser.add_argument("--synthetic-defocus-mode", choices=["gaussian", "disk", "mixed", "realistic"], default="gaussian")
    parser.add_argument(
        "--synthetic-defocus-partial-prob",
        type=float,
        default=0.0,
        help="Probability that synthetic defocus affects only a smooth random region.",
    )
    parser.add_argument("--synthetic-motion-prob", type=float, default=0.65)
    parser.add_argument("--synthetic-motion-min-length", type=int, default=5)
    parser.add_argument("--synthetic-motion-max-length", type=int, default=31)
    parser.add_argument("--synthetic-gaussian-max-sigma", type=float, default=3.0)
    parser.add_argument(
        "--sample-candidate-crops",
        type=int,
        default=8,
        help="For --dataset sample-defocus, pick the most detailed crop from this many random candidates.",
    )
    parser.add_argument("--gradient-loss-weight", type=float, default=0.15)
    parser.add_argument("--laplacian-loss-weight", type=float, default=0.0)
    parser.add_argument("--ssim-loss-weight", type=float, default=0.0)
    parser.add_argument("--high-frequency-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--dark-halo-loss-weight",
        type=float,
        default=0.0,
        help="Penalize prediction luma that becomes darker than the target on broad defocus edges.",
    )
    parser.add_argument(
        "--dark-halo-loss-margin",
        type=float,
        default=0.01,
        help="Allowed luma darkening before dark-halo loss is applied.",
    )
    parser.add_argument(
        "--soft-edge-consistency-loss-weight",
        type=float,
        default=0.0,
        help="Penalize artificial edge gradients on broad defocus boundaries.",
    )
    parser.add_argument(
        "--soft-edge-consistency-margin",
        type=float,
        default=0.015,
        help="Allowed extra luma gradient before soft-edge consistency loss is applied.",
    )
    parser.add_argument("--soft-edge-loss-kernel-size", type=int, default=13)
    parser.add_argument("--charbonnier", action="store_true", help="Use Charbonnier instead of plain L1 for the reconstruction term.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save-every-steps", type=int, default=0, help="Write an intermediate checkpoint every N steps.")
    parser.add_argument("--validate-every-steps", type=int, default=0, help="Run paired validation every N optimizer steps.")
    parser.add_argument("--val-data", type=Path, help="Validation dataset root. Enables validation when set.")
    parser.add_argument(
        "--val-dataset",
        choices=["realblur", "reloblur", "rsblur", "dpdd", "paired"],
        help="Validation dataset type. Defaults to --dataset when it is paired.",
    )
    parser.add_argument("--val-subset", choices=["J", "R"], help="Validation RealBlur subset. Defaults to --subset.")
    parser.add_argument("--val-split", default="val", help="Validation split name.")
    parser.add_argument(
        "--val-dpdd-view",
        choices=["combined", "left", "right"],
        help="Validation DPDD view. Defaults to --dpdd-view.",
    )
    parser.add_argument(
        "--val-rsblur-source",
        choices=["real", "avg65", "avg65_mask"],
        help="Validation RSBlur blurry input source. Defaults to --rsblur-source.",
    )
    parser.add_argument("--val-pairs-file", type=Path, help="Validation text file with blur/sharp path pairs.")
    parser.add_argument("--val-blur-dir", type=Path, help="Validation blurry-image directory.")
    parser.add_argument("--val-sharp-dir", type=Path, help="Validation sharp-image directory.")
    parser.add_argument("--val-crop-size", type=int, help="Validation center crop size. Defaults to --crop-size.")
    parser.add_argument("--val-max-images", type=int, default=16, help="Maximum validation pairs to evaluate. 0 means all.")
    parser.add_argument(
        "--val-synthetic-defocus",
        action="store_true",
        help="Validate on fixed synthetic defocus generated from validation sharp targets instead of the paired blurry images.",
    )
    parser.add_argument("--val-synthetic-defocus-radius", type=float, default=4.0)
    parser.add_argument("--val-synthetic-defocus-mode", choices=["gaussian", "disk", "mixed", "realistic"], default="mixed")
    parser.add_argument("--val-synthetic-defocus-partial-prob", type=float, default=0.65)
    parser.add_argument("--val-synthetic-defocus-seed", type=int, default=8)
    parser.add_argument(
        "--val-paired-guard-weight",
        type=float,
        default=0.0,
        help="When validating synthetic defocus, subtract this times any paired-validation regression from the best-checkpoint score.",
    )
    parser.add_argument(
        "--val-paired-guard-min-delta",
        type=float,
        default=0.0,
        help="Minimum acceptable paired delta for guarded synthetic validation.",
    )
    parser.add_argument(
        "--best-output",
        type=Path,
        help="Checkpoint path for the best validation delta. Defaults to output stem plus .best.",
    )
    parser.add_argument("--model", choices=["tiny", "nagi"], default="nagi")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--middle-blocks", type=int, default=4)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path, help="Checkpoint to load before continuing training.")


def train_from_args(args: argparse.Namespace) -> None:
    device = pick_train_device(args.device)
    args.output = Path(args.output)
    if args.dataset == "synthetic":
        dataset = SyntheticBlurDataset(
            args.data,
            crop_size=args.crop_size,
            steps_per_epoch=args.steps_per_epoch,
            source_transfer=args.source_transfer,
            identity_prob=args.identity_prob,
            motion_prob=args.synthetic_motion_prob,
            motion_min_length=args.synthetic_motion_min_length,
            motion_max_length=args.synthetic_motion_max_length,
            gaussian_max_sigma=args.synthetic_gaussian_max_sigma,
        )
        print(
            f"dataset=synthetic root={args.data} source_transfer={args.source_transfer} "
            f"identity_prob={args.identity_prob:.3f} motion_prob={args.synthetic_motion_prob:.2f} "
            f"motion_length={args.synthetic_motion_min_length}-{args.synthetic_motion_max_length}",
            flush=True,
        )
    elif args.dataset == "sample-defocus":
        dataset = ImageFolderDefocusDataset(
            args.data,
            crop_size=args.crop_size,
            steps_per_epoch=args.steps_per_epoch,
            source_transfer=args.source_transfer,
            identity_prob=args.identity_prob,
            synthetic_defocus_min_radius=args.synthetic_defocus_min_radius,
            synthetic_defocus_max_radius=args.synthetic_defocus_max_radius,
            synthetic_defocus_mode=args.synthetic_defocus_mode,
            synthetic_defocus_partial_prob=args.synthetic_defocus_partial_prob,
            candidate_crops=args.sample_candidate_crops,
        )
        print(
            f"dataset=sample-defocus root={args.data} source_transfer={args.source_transfer} "
            f"identity_prob={args.identity_prob:.3f} synthetic_defocus_mode={args.synthetic_defocus_mode} "
            f"radius={args.synthetic_defocus_min_radius:.2f}-{args.synthetic_defocus_max_radius:.2f} "
            f"partial_prob={args.synthetic_defocus_partial_prob:.3f} candidate_crops={args.sample_candidate_crops}",
            flush=True,
        )
    elif args.dataset == "mixed":
        mixes = args.mix or ["reloblur", "rsblur"]
        groups = find_mixed_pair_groups(
            args.data,
            mixes=mixes,
            realblur_subset=args.subset,
            realblur_split=args.split,
            rsblur_blur_source=args.rsblur_source,
        )
        dataset = MixedPairedBlurDataset(
            groups,
            crop_size=args.crop_size,
            steps_per_epoch=args.steps_per_epoch,
            source_transfer=args.source_transfer,
            identity_prob=args.identity_prob,
            synthetic_defocus_prob=args.synthetic_defocus_prob,
            synthetic_defocus_min_radius=args.synthetic_defocus_min_radius,
            synthetic_defocus_max_radius=args.synthetic_defocus_max_radius,
            synthetic_defocus_mode=args.synthetic_defocus_mode,
            synthetic_defocus_partial_prob=args.synthetic_defocus_partial_prob,
        )
        group_text = ", ".join(f"{group.name}:{len(group.pairs)}" for group in groups)
        print(
            f"dataset=mixed groups=[{group_text}] source_transfer={args.source_transfer} "
            f"identity_prob={args.identity_prob:.3f}",
            flush=True,
        )
    else:
        pairs = resolve_paired_dataset(
            args.dataset,
            args.data,
            subset=args.subset,
            split=args.split,
            dpdd_view=args.dpdd_view,
            rsblur_source=args.rsblur_source,
            pairs_file=args.pairs_file,
            blur_dir=args.blur_dir,
            sharp_dir=args.sharp_dir,
        )
        dataset = PairedBlurDataset(
            pairs,
            crop_size=args.crop_size,
            steps_per_epoch=args.steps_per_epoch,
            source_transfer=args.source_transfer,
            identity_prob=args.identity_prob,
            synthetic_defocus_prob=args.synthetic_defocus_prob,
            synthetic_defocus_min_radius=args.synthetic_defocus_min_radius,
            synthetic_defocus_max_radius=args.synthetic_defocus_max_radius,
            synthetic_defocus_mode=args.synthetic_defocus_mode,
            synthetic_defocus_partial_prob=args.synthetic_defocus_partial_prob,
        )
        print(
            f"dataset={args.dataset} pairs={len(pairs)} subset={args.subset} "
            f"split={args.split} source_transfer={args.source_transfer} "
            f"identity_prob={args.identity_prob:.3f} synthetic_defocus_prob={args.synthetic_defocus_prob:.3f} "
            f"synthetic_defocus_mode={args.synthetic_defocus_mode} partial_prob={args.synthetic_defocus_partial_prob:.3f}",
            flush=True,
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    print(f"optimizer_steps_per_epoch={len(loader)} batch_size={args.batch_size}", flush=True)

    if args.resume:
        model = load_checkpoint(args.resume, device=device)
        print(f"resume={args.resume}", flush=True)
    else:
        model = create_model(
            name=args.model,
            width=args.width,
            blocks=args.blocks,
            middle_blocks=args.middle_blocks,
            levels=args.levels,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    l1 = nn.L1Loss()
    global_step = 0
    val_pairs: list[ImagePair] = []
    best_score = -float("inf")
    best_output = args.best_output or args.output.with_name(f"{args.output.stem}.best{args.output.suffix}")
    if args.val_data is not None:
        val_dataset = args.val_dataset or (
            args.dataset if args.dataset not in {"synthetic", "sample-defocus", "mixed"} else None
        )
        if val_dataset is None:
            raise ValueError("--val-dataset is required when validating a synthetic or mixed training run")
        val_pairs = resolve_paired_dataset(
            val_dataset,
            args.val_data,
            subset=args.val_subset or args.subset,
            split=args.val_split,
            dpdd_view=args.val_dpdd_view or args.dpdd_view,
            rsblur_source=args.val_rsblur_source or args.rsblur_source,
            pairs_file=args.val_pairs_file,
            blur_dir=args.val_blur_dir,
            sharp_dir=args.val_sharp_dir,
        )
        print(
            f"validation dataset={val_dataset} pairs={len(val_pairs)} split={args.val_split} "
            f"crop_size={args.val_crop_size or args.crop_size} max_images={args.val_max_images} "
            f"best_output={best_output}",
            flush=True,
        )

    def run_validation(label: str) -> None:
        nonlocal best_score
        if not val_pairs:
            return
        paired_guard_metrics = None
        if args.val_synthetic_defocus:
            metrics = evaluate_synthetic_defocus_direct(
                model,
                val_pairs,
                device=device,
                crop_size=args.val_crop_size or args.crop_size,
                max_images=args.val_max_images,
                source_transfer=args.source_transfer,
                radius=args.val_synthetic_defocus_radius,
                mode=args.val_synthetic_defocus_mode,
                partial_prob=args.val_synthetic_defocus_partial_prob,
                seed=args.val_synthetic_defocus_seed,
            )
            validation_kind = (
                f"synthetic_defocus mode={args.val_synthetic_defocus_mode} "
                f"radius={args.val_synthetic_defocus_radius:.2f} "
                f"partial_prob={args.val_synthetic_defocus_partial_prob:.2f}"
            )
            if args.val_paired_guard_weight > 0.0:
                paired_guard_metrics = evaluate_pairs_direct(
                    model,
                    val_pairs,
                    device=device,
                    crop_size=args.val_crop_size or args.crop_size,
                    max_images=args.val_max_images,
                    source_transfer=args.source_transfer,
                )
        else:
            metrics = evaluate_pairs_direct(
                model,
                val_pairs,
                device=device,
                crop_size=args.val_crop_size or args.crop_size,
                max_images=args.val_max_images,
                source_transfer=args.source_transfer,
            )
            validation_kind = "paired"
        delta = metrics["delta_psnr"]
        paired_delta = paired_guard_metrics["delta_psnr"] if paired_guard_metrics is not None else None
        score = validation_selection_score(
            delta,
            paired_delta=paired_delta,
            paired_guard_weight=args.val_paired_guard_weight,
            paired_guard_min_delta=args.val_paired_guard_min_delta,
        )
        guard_text = ""
        if paired_guard_metrics is not None:
            guard_text = (
                f" paired_guard_delta={paired_delta:+.4f} "
                f"paired_guard_min={args.val_paired_guard_min_delta:+.4f} "
                f"score={score:+.4f}"
            )
        print(
            f"validation {label} kind={validation_kind} count={int(metrics['count'])} "
            f"baseline_psnr={metrics['baseline_psnr']:.4f} "
            f"deblur_psnr={metrics['deblur_psnr']:.4f} delta_psnr={delta:+.4f} "
            f"best_score={best_score:+.4f}{guard_text}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                best_output,
                model,
                width=args.width,
                blocks=args.blocks,
                middle_blocks=args.middle_blocks,
                levels=args.levels,
                model_name=args.model,
            )
            print(f"validation best_saved={best_output} score={best_score:+.4f} delta_psnr={delta:+.4f}", flush=True)

    run_validation("initial")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (blurred, sharp) in enumerate(loader, start=1):
            global_step += 1
            blurred = blurred.to(device)
            sharp = sharp.to(device)
            pred = model(blurred)
            reconstruction = charbonnier_loss(pred, sharp) if args.charbonnier else l1(pred, sharp)
            loss = reconstruction + float(args.gradient_loss_weight) * gradient_loss(pred, sharp)
            if args.laplacian_loss_weight > 0.0:
                loss = loss + float(args.laplacian_loss_weight) * laplacian_loss(pred, sharp)
            if args.ssim_loss_weight > 0.0:
                loss = loss + float(args.ssim_loss_weight) * ssim_loss(pred, sharp)
            if args.high_frequency_loss_weight > 0.0:
                loss = loss + float(args.high_frequency_loss_weight) * high_frequency_loss(pred, sharp)
            if args.dark_halo_loss_weight > 0.0:
                loss = loss + float(args.dark_halo_loss_weight) * dark_halo_loss(
                    pred,
                    sharp,
                    blurred,
                    margin=args.dark_halo_loss_margin,
                    mask_kernel_size=args.soft_edge_loss_kernel_size,
                )
            if args.soft_edge_consistency_loss_weight > 0.0:
                loss = loss + float(args.soft_edge_consistency_loss_weight) * soft_edge_consistency_loss(
                    pred,
                    sharp,
                    blurred,
                    margin=args.soft_edge_consistency_margin,
                    mask_kernel_size=args.soft_edge_loss_kernel_size,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu())
            if step % 50 == 0:
                print(f"epoch={epoch} step={step} loss={running / step:.5f}", flush=True)
            if args.save_every_steps > 0 and step % args.save_every_steps == 0:
                save_checkpoint(
                    args.output,
                    model,
                    width=args.width,
                    blocks=args.blocks,
                    middle_blocks=args.middle_blocks,
                    levels=args.levels,
                    model_name=args.model,
                )
                step_path = args.output.with_name(f"{args.output.stem}.step{global_step:06d}{args.output.suffix}")
                save_checkpoint(
                    step_path,
                    model,
                    width=args.width,
                    blocks=args.blocks,
                    middle_blocks=args.middle_blocks,
                    levels=args.levels,
                    model_name=args.model,
                )
            if args.validate_every_steps > 0 and global_step % args.validate_every_steps == 0:
                run_validation(f"epoch={epoch} step={step} global_step={global_step}")
        print(f"epoch={epoch} loss={running / max(1, len(loader)):.5f}", flush=True)
        save_checkpoint(
            args.output,
            model,
            width=args.width,
            blocks=args.blocks,
            middle_blocks=args.middle_blocks,
            levels=args.levels,
            model_name=args.model,
        )


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train NagiDeblurNet from synthetic blur or paired RealBlur data.")
    add_train_arguments(parser)
    train_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    train_main()
