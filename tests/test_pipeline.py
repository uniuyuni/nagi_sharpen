from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageFilter
from torch import nn
import torch

from nagi_sharpen.blur_detection import blur_metrics
from nagi_sharpen.datasets import (
    ImageFolderDefocusDataset,
    ImagePair,
    PairedBlurDataset,
    find_dpdd_pairs,
    find_mixed_pair_groups,
    find_reloblur_pairs,
    find_rsblur_pairs,
)
from nagi_sharpen.expression import (
    ExpressionConfig,
    ExpressionMaps,
    ExpressionRefinementHead,
    apply_expression_refinement,
    build_expression_inputs,
)
from nagi_sharpen.models import create_model, load_checkpoint, save_checkpoint
from nagi_sharpen.presets import (
    DPDD_GUARD_CHECKPOINT,
    STAGE9_CHECKPOINT,
    STAGE11_CHECKPOINT,
    STAGE12_CHECKPOINT,
    STAGE13_CHECKPOINT,
    STAGE15_GUARDED_REFINE_CHECKPOINT,
    load_preset,
)
from nagi_sharpen.tile_inference import (
    DeblurConfig,
    DeblurPipeline,
    apply_dark_halo_guard,
    apply_detail_boost,
    apply_local_contrast_boost,
    apply_petal_detail_generation,
    apply_petal_edge_clarity,
    apply_petal_texture_synthesis,
    apply_soft_edge_refine,
    apply_soft_edge_tone_refine,
    defocus_activity_map,
    stabilize_prediction,
)
from nagi_sharpen.train import (
    dark_halo_loss,
    evaluate_pairs_direct,
    evaluate_synthetic_defocus_direct,
    high_frequency_loss,
    soft_edge_consistency_loss,
    soft_defocus_edge_mask,
    ssim_loss,
    validation_selection_score,
)


def test_blur_metrics_rank_blurred_image() -> None:
    sharp = np.zeros((128, 128, 3), dtype=np.uint8)
    sharp[24:104, 32:96] = 255
    sharp[60:68, :] = 30
    blurred = np.asarray(Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(radius=3)))

    sharp_score = float(blur_metrics(sharp)["blur_score"])
    blurred_score = float(blur_metrics(blurred)["blur_score"])

    assert blurred_score > sharp_score


def test_classical_pipeline_writes_output(tmp_path) -> None:
    sharp = np.zeros((192, 256, 3), dtype=np.uint8)
    sharp[:, :, 0] = np.linspace(0, 255, sharp.shape[1], dtype=np.uint8)
    sharp[40:140, 70:180, 1] = 220
    sharp[80:90, :, 2] = 255
    source = tmp_path / "input.png"
    output = tmp_path / "output.png"
    Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(radius=2)).save(source)

    config = DeblurConfig(
        tile_size=96,
        overlap=32,
        context=8,
        device="cpu",
        classical=True,
        verbose=False,
        prefer_vips=False,
    )
    DeblurPipeline(config).run(source, output)

    result = Image.open(output)
    assert result.size == (256, 192)


def test_run_array_preserves_hdr_float_range() -> None:
    image = np.zeros((96, 128, 3), dtype=np.float32)
    image[..., 0] = np.linspace(0.0, 4.0, image.shape[1], dtype=np.float32)
    image[30:70, 40:90, 1] = 2.5

    config = DeblurConfig(
        tile_size=64,
        overlap=16,
        context=4,
        device="cpu",
        classical=True,
        verbose=False,
        input_transfer="linear",
        output_transfer="linear",
        reference_max_size=64,
    )
    output = DeblurPipeline(config).run_array(image)

    assert output.dtype == np.float32
    assert output.shape == image.shape
    assert float(output.max()) > 1.0


def test_reloblur_and_rsblur_pair_discovery(tmp_path) -> None:
    reloblur_case = tmp_path / "ReLoBlur" / "s01" / "00"
    reloblur_case.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(reloblur_case / "00_blur.png")
    Image.new("RGB", (8, 8)).save(reloblur_case / "00_sharp.png")

    rsblur_case = tmp_path / "RSBlur" / "0001" / "000022"
    (rsblur_case / "real_blur").mkdir(parents=True)
    (rsblur_case / "gt").mkdir()
    Image.new("RGB", (8, 8)).save(rsblur_case / "real_blur" / "real_blur.png")
    Image.new("RGB", (8, 8)).save(rsblur_case / "gt" / "gt_sharp.png")

    assert len(find_reloblur_pairs(tmp_path / "ReLoBlur")) == 1
    assert len(find_rsblur_pairs(tmp_path / "RSBlur")) == 1
    groups = find_mixed_pair_groups(tmp_path, ["reloblur", "rsblur"])
    assert [(group.name, len(group.pairs)) for group in groups] == [("reloblur", 1), ("rsblur-real", 1)]


def test_dpdd_pair_discovery_supports_hf_export_layout(tmp_path) -> None:
    source_dir = tmp_path / "DPDD" / "validation" / "source"
    target_dir = tmp_path / "DPDD" / "validation" / "target"
    source_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(source_dir / "000001.png")
    Image.new("RGB", (8, 8)).save(target_dir / "000001.png")

    pairs = find_dpdd_pairs(tmp_path / "DPDD", split="validation")

    assert len(pairs) == 1
    assert pairs[0].blur.name == "000001.png"
    assert pairs[0].sharp.name == "000001.png"


def test_dpdd_pair_discovery_supports_official_view_layout(tmp_path) -> None:
    source_dir = tmp_path / "DPDD" / "train_c" / "source"
    target_dir = tmp_path / "DPDD" / "train_c" / "target"
    source_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(source_dir / "1P0A0890.png")
    Image.new("RGB", (8, 8)).save(target_dir / "1P0A0891.png")

    pairs = find_dpdd_pairs(tmp_path / "DPDD", split="train", view="combined")

    assert len(pairs) == 1
    assert pairs[0].blur.name == "1P0A0890.png"
    assert pairs[0].sharp.name == "1P0A0891.png"


def test_dpdd_pair_discovery_supports_val_alias_layout(tmp_path) -> None:
    source_dir = tmp_path / "DPDD" / "val_c" / "source"
    target_dir = tmp_path / "DPDD" / "val_c" / "target"
    source_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(source_dir / "000000.png")
    Image.new("RGB", (8, 8)).save(target_dir / "000000.png")

    pairs = find_dpdd_pairs(tmp_path / "DPDD", split="validation", view="combined")

    assert len(pairs) == 1
    assert pairs[0].blur.name == "000000.png"
    assert pairs[0].sharp.name == "000000.png"


def test_direct_validation_reports_identity_delta(tmp_path) -> None:
    blur_dir = tmp_path / "blur"
    sharp_dir = tmp_path / "sharp"
    blur_dir.mkdir()
    sharp_dir.mkdir()
    blurred = np.zeros((32, 32, 3), dtype=np.uint8)
    sharp = np.full((32, 32, 3), 255, dtype=np.uint8)
    Image.fromarray(blurred).save(blur_dir / "000.png")
    Image.fromarray(sharp).save(sharp_dir / "000.png")

    pairs = find_dpdd_pairs(tmp_path, split="train")
    metrics = evaluate_pairs_direct(
        nn.Identity(),
        pairs,
        device="cpu",
        crop_size=16,
        max_images=1,
        source_transfer="srgb",
    )

    assert metrics["count"] == 1
    assert metrics["delta_psnr"] == 0.0


def test_paired_dataset_can_mix_synthetic_defocus(tmp_path) -> None:
    sharp_path = tmp_path / "sharp.png"
    blur_path = tmp_path / "blur.png"
    sharp = np.zeros((64, 64, 3), dtype=np.uint8)
    sharp[16:48, 16:48] = 255
    Image.fromarray(sharp).save(sharp_path)
    Image.fromarray(sharp).save(blur_path)

    dataset = PairedBlurDataset(
        [ImagePair(blur=blur_path, sharp=sharp_path)],
        crop_size=64,
        steps_per_epoch=1,
        source_transfer="linear",
        synthetic_defocus_prob=1.0,
        synthetic_defocus_min_radius=3.0,
        synthetic_defocus_max_radius=3.0,
    )
    blurred, target = dataset[0]

    assert float(torch.mean(torch.abs(blurred - target))) > 0.01


def test_paired_dataset_can_make_partial_synthetic_defocus(tmp_path) -> None:
    sharp_path = tmp_path / "sharp_partial.png"
    blur_path = tmp_path / "blur_partial.png"
    sharp = np.zeros((96, 96, 3), dtype=np.uint8)
    sharp[:, :, 0] = np.linspace(0, 255, sharp.shape[1], dtype=np.uint8)
    sharp[24:72, 24:72, 1] = 255
    Image.fromarray(sharp).save(sharp_path)
    Image.fromarray(sharp).save(blur_path)

    dataset = PairedBlurDataset(
        [ImagePair(blur=blur_path, sharp=sharp_path)],
        crop_size=96,
        steps_per_epoch=1,
        source_transfer="linear",
        synthetic_defocus_prob=1.0,
        synthetic_defocus_min_radius=4.0,
        synthetic_defocus_max_radius=4.0,
        synthetic_defocus_mode="mixed",
        synthetic_defocus_partial_prob=1.0,
    )
    blurred, target = dataset[0]
    delta = torch.mean(torch.abs(blurred - target), dim=0)

    assert float(delta.max()) > 0.02
    assert float(delta.min()) < float(delta.max())


def test_paired_dataset_can_make_realistic_synthetic_defocus(tmp_path) -> None:
    sharp_path = tmp_path / "sharp_realistic.png"
    blur_path = tmp_path / "blur_realistic.png"
    sharp = np.zeros((96, 96, 3), dtype=np.uint8)
    sharp[:, :, 0] = np.linspace(0, 255, sharp.shape[1], dtype=np.uint8)
    sharp[:, :, 1] = np.linspace(255, 0, sharp.shape[0], dtype=np.uint8)[:, None]
    sharp[20:76, 28:68, 2] = 255
    Image.fromarray(sharp).save(sharp_path)
    Image.fromarray(sharp).save(blur_path)

    dataset = PairedBlurDataset(
        [ImagePair(blur=blur_path, sharp=sharp_path)],
        crop_size=96,
        steps_per_epoch=1,
        source_transfer="linear",
        synthetic_defocus_prob=1.0,
        synthetic_defocus_min_radius=4.0,
        synthetic_defocus_max_radius=4.0,
        synthetic_defocus_mode="realistic",
        synthetic_defocus_partial_prob=1.0,
    )
    blurred, target = dataset[0]

    assert float(torch.mean(torch.abs(blurred - target))) > 0.005


def test_image_folder_defocus_dataset_prefers_detailed_crops(tmp_path) -> None:
    image = np.full((96, 160, 3), 128, dtype=np.uint8)
    checker = ((np.indices((96, 64)).sum(axis=0) % 2) * 255).astype(np.uint8)
    image[:, 96:, :] = checker[..., None]
    Image.fromarray(image).save(tmp_path / "sample.png")

    dataset = ImageFolderDefocusDataset(
        tmp_path,
        crop_size=64,
        steps_per_epoch=1,
        source_transfer="linear",
        identity_prob=1.0,
        candidate_crops=24,
    )
    blurred, target = dataset[0]

    assert torch.equal(blurred, target)
    assert float(target.std()) > 0.15


def test_image_folder_defocus_dataset_creates_blur_input(tmp_path) -> None:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, image.shape[1], dtype=np.uint8)
    image[20:76, 20:76, 1] = 255
    Image.fromarray(image).save(tmp_path / "sample.png")

    dataset = ImageFolderDefocusDataset(
        tmp_path,
        crop_size=96,
        steps_per_epoch=1,
        source_transfer="linear",
        identity_prob=0.0,
        synthetic_defocus_min_radius=4.0,
        synthetic_defocus_max_radius=4.0,
        synthetic_defocus_mode="realistic",
        synthetic_defocus_partial_prob=1.0,
    )
    blurred, target = dataset[0]

    assert float(torch.mean(torch.abs(blurred - target))) > 0.005


def test_structure_losses_are_zero_for_identical_tensors() -> None:
    image = torch.rand(1, 3, 24, 24)

    assert float(ssim_loss(image, image)) < 1e-6
    assert float(high_frequency_loss(image, image)) == 0.0
    assert float(dark_halo_loss(image, image, image)) == 0.0
    assert float(soft_edge_consistency_loss(image, image, image)) == 0.0


def test_defocus_edge_losses_penalize_dark_artificial_rims() -> None:
    x = torch.linspace(0.0, 1.0, 64).view(1, 1, 1, 64)
    soft_edge = 0.15 + 0.75 * torch.sigmoid((x - 0.5) * 12.0)
    target = soft_edge.repeat(1, 3, 48, 1)
    blurred = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(target, (5, 5, 5, 5), mode="reflect"),
        kernel_size=11,
        stride=1,
    )
    pred = target.clone()
    pred[:, :, :, 28:33] -= 0.08

    mask = soft_defocus_edge_mask(blurred, target)
    safe = dark_halo_loss(target, target, blurred)
    halo = dark_halo_loss(pred, target, blurred, margin=0.005)
    edge = soft_edge_consistency_loss(pred, target, blurred, margin=0.002)

    assert mask.shape == target[:, :1].shape
    assert float(mask.mean()) > 0.0
    assert float(safe) == 0.0
    assert float(halo) > 0.0
    assert float(edge) > 0.0


def test_validation_selection_score_penalizes_paired_regression() -> None:
    unguarded = validation_selection_score(0.80, paired_delta=-0.05, paired_guard_weight=0.0)
    guarded_bad = validation_selection_score(0.80, paired_delta=-0.05, paired_guard_weight=2.0)
    guarded_good = validation_selection_score(0.72, paired_delta=0.03, paired_guard_weight=2.0)

    assert unguarded == 0.80
    assert guarded_bad == pytest.approx(0.70)
    assert guarded_good == 0.72
    assert guarded_good > guarded_bad


def test_checkpoint_save_prefers_model_config_after_resume(tmp_path) -> None:
    path = tmp_path / "large.pt"
    resumed_path = tmp_path / "resumed.pt"
    model = create_model("nagi", width=48, blocks=3, middle_blocks=6, levels=3)
    save_checkpoint(path, model, model_name="nagi", width=32, blocks=2, middle_blocks=4, levels=3)

    resumed = load_checkpoint(path, device=torch.device("cpu"))
    save_checkpoint(resumed_path, resumed, model_name="nagi", width=32, blocks=2, middle_blocks=4, levels=3)
    reloaded = load_checkpoint(resumed_path, device=torch.device("cpu"))

    assert reloaded.checkpoint_config["width"] == 48
    assert reloaded.checkpoint_config["blocks"] == 3
    assert reloaded.checkpoint_config["middle_blocks"] == 6


def test_synthetic_defocus_validation_reports_identity_delta(tmp_path) -> None:
    source_dir = tmp_path / "DPDD" / "val_c" / "source"
    target_dir = tmp_path / "DPDD" / "val_c" / "target"
    source_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    sharp = np.zeros((64, 64, 3), dtype=np.uint8)
    sharp[:, :, 0] = np.linspace(0, 255, sharp.shape[1], dtype=np.uint8)
    sharp[18:46, 18:46, 1] = 255
    Image.fromarray(sharp).save(source_dir / "000000.png")
    Image.fromarray(sharp).save(target_dir / "000000.png")

    pairs = find_dpdd_pairs(tmp_path / "DPDD", split="val")
    metrics = evaluate_synthetic_defocus_direct(
        nn.Identity(),
        pairs,
        device=torch.device("cpu"),
        crop_size=64,
        max_images=1,
        source_transfer="srgb",
        radius=3.0,
        mode="realistic",
        partial_prob=1.0,
        seed=12,
    )

    assert metrics["count"] == 1
    assert metrics["delta_psnr"] == 0.0


def test_stage5_preset_loads_packaged_checkpoint() -> None:
    config, checkpoint = load_preset("stage5")

    assert checkpoint == DPDD_GUARD_CHECKPOINT
    assert config.input_transfer == "linear"
    assert config.output_transfer == "linear"
    assert config.residual_scale > 0.5
    assert config.artifact_safe is True


def test_stage5_visual_preset_enables_detail_boost() -> None:
    config, checkpoint = load_preset("stage5-visual")

    assert checkpoint == DPDD_GUARD_CHECKPOINT
    assert config.detail_boost_amount > 0.0
    assert config.detail_boost_max_residual is not None


def test_stage9_visual_presets_are_stronger_than_stage5_visual() -> None:
    stage5, _ = load_preset("stage5-visual")
    stage9_visual, checkpoint = load_preset("stage9-visual")
    stage9_strong, strong_checkpoint = load_preset("stage9-strong")

    assert checkpoint == STAGE9_CHECKPOINT
    assert strong_checkpoint == STAGE9_CHECKPOINT
    assert stage9_visual.detail_boost_amount > stage5.detail_boost_amount
    assert stage9_strong.detail_boost_amount > stage9_visual.detail_boost_amount


def test_stage11_visual_presets_load_packaged_checkpoint() -> None:
    stage11_visual, checkpoint = load_preset("stage11-visual")
    stage11_strong, strong_checkpoint = load_preset("stage11-strong")

    assert checkpoint == STAGE11_CHECKPOINT
    assert strong_checkpoint == STAGE11_CHECKPOINT
    assert stage11_visual.input_transfer == "linear"
    assert stage11_strong.detail_boost_amount > stage11_visual.detail_boost_amount


def test_stage12_visual_presets_load_packaged_checkpoint() -> None:
    stage12_visual, checkpoint = load_preset("stage12-visual")
    stage12_strong, strong_checkpoint = load_preset("stage12-strong")

    assert checkpoint == STAGE12_CHECKPOINT
    assert strong_checkpoint == STAGE12_CHECKPOINT
    assert stage12_visual.input_transfer == "linear"
    assert stage12_strong.detail_boost_amount > stage12_visual.detail_boost_amount


def test_stage13_visual_presets_load_packaged_checkpoint() -> None:
    stage13_visual, checkpoint = load_preset("stage13-visual")
    stage13_strong, strong_checkpoint = load_preset("stage13-strong")

    assert checkpoint == STAGE13_CHECKPOINT
    assert strong_checkpoint == STAGE13_CHECKPOINT
    assert stage13_visual.input_transfer == "linear"
    assert stage13_strong.detail_boost_amount > stage13_visual.detail_boost_amount


def test_stage13_adaptive_presets_enable_local_strength() -> None:
    adaptive, checkpoint = load_preset("stage13-adaptive")
    adaptive_strong, strong_checkpoint = load_preset("stage13-adaptive-strong")

    assert checkpoint == STAGE13_CHECKPOINT
    assert strong_checkpoint == STAGE13_CHECKPOINT
    assert adaptive.adaptive_residual_amount > 0.0
    assert adaptive.adaptive_blur_weight > 0.0
    assert adaptive.detail_boost_residual_weight > 0.0
    assert adaptive_strong.adaptive_residual_amount > adaptive.adaptive_residual_amount


def test_stage13_defocus_map_presets_enable_defocus_guidance() -> None:
    mapped, checkpoint = load_preset("stage13-defocus-map")
    mapped_strong, strong_checkpoint = load_preset("stage13-defocus-map-strong")

    assert checkpoint == STAGE13_CHECKPOINT
    assert strong_checkpoint == STAGE13_CHECKPOINT
    assert mapped.defocus_map_amount > 0.0
    assert mapped.defocus_map_detail_weight > 0.0
    assert mapped_strong.defocus_map_amount > mapped.defocus_map_amount
    assert mapped_strong.detail_boost_amount > mapped.detail_boost_amount
    assert mapped.local_contrast_amount == 0.0
    assert mapped_strong.local_contrast_amount > 0.0
    assert mapped.soft_edge_refine_amount == 0.0
    assert mapped_strong.soft_edge_refine_halo_suppression > 0.0
    assert mapped_strong.soft_edge_refine_amount == 0.0
    assert mapped_strong.soft_edge_tone_amount > 0.0
    assert mapped_strong.dark_halo_guard_amount > 0.0
    assert mapped_strong.detail_boost_soft_edge_suppression > 0.0


def test_stage15_petal_presets_are_opt_in_and_distinct() -> None:
    stage15, checkpoint = load_preset("stage15")
    petal_generate, generate_checkpoint = load_preset("stage15-petal-generate")
    petal_natural, natural_checkpoint = load_preset("stage15-petal-natural")
    petal_vivid, vivid_checkpoint = load_preset("stage15-petal-vivid")

    assert checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert generate_checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert natural_checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert vivid_checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert stage15.petal_edge_clarity_amount == 0.0
    assert petal_generate.petal_edge_clarity_amount > 0.0
    assert petal_natural.petal_edge_clarity_amount > 0.0
    assert petal_vivid.petal_edge_clarity_amount > petal_natural.petal_edge_clarity_amount
    assert petal_natural.petal_texture_amount == 0.0
    assert petal_vivid.petal_texture_amount == 0.0


def test_stage16_petal_generative_preset_enables_generated_detail() -> None:
    stage16, checkpoint = load_preset("stage16-petal-generative")

    assert checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert stage16.petal_detail_amount > 0.0
    assert stage16.petal_detail_max_delta > 0.0
    assert stage16.petal_texture_amount == 0.0


def test_stage17_petal_expressive_preset_enables_expression_delta() -> None:
    stage17, checkpoint = load_preset("stage17-petal-expressive")

    assert checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert stage17.expression_detail_amount > 0.0
    assert stage17.expression_detail_max_delta > 0.0
    assert stage17.petal_edge_clarity_amount > 0.0


def test_stage18_petal_focused_preset_adds_neutral_suppression() -> None:
    stage18, checkpoint = load_preset("stage18-petal-focused")

    assert checkpoint == STAGE15_GUARDED_REFINE_CHECKPOINT
    assert stage18.expression_detail_amount > 0.0
    assert stage18.expression_detail_neutral_suppression > 0.0
    assert stage18.expression_detail_petal_floor < 0.2


def test_stage16_is_not_a_short_default_alias() -> None:
    with pytest.raises(ValueError):
        load_preset("stage16")


def test_expression_config_detects_enabled_effects() -> None:
    disabled = ExpressionConfig()
    enabled = ExpressionConfig.from_deblur_config(
        DeblurConfig(detail_boost_amount=0.2, petal_detail_amount=0.1)
    )

    assert not disabled.has_any_effect
    assert enabled.has_any_effect


def test_apply_expression_refinement_matches_legacy_sequence() -> None:
    original = np.zeros((48, 64, 3), dtype=np.float32)
    original[:] = [0.20, 0.18, 0.18]
    original[10:38, 12:52] = [1.06, 0.42, 0.90]
    restored = original.copy()
    cfg = DeblurConfig(
        detail_boost_amount=0.4,
        detail_boost_radius=2,
        detail_boost_threshold=0.08,
        soft_edge_refine_amount=0.25,
        soft_edge_refine_radius=2,
        petal_edge_clarity_amount=0.8,
        petal_edge_clarity_radius=2,
        petal_texture_luma_min=0.25,
        petal_texture_pink_threshold=0.03,
        petal_texture_defocus_weight=0.0,
        petal_texture_soft_edge_weight=0.0,
        petal_detail_amount=0.5,
        petal_detail_scale=12.0,
        petal_detail_fine_scale=5.0,
        defocus_map_radius=6,
        defocus_map_percentile=80.0,
    )

    legacy = apply_detail_boost(original, restored, cfg)
    legacy = apply_local_contrast_boost(original, legacy, cfg)
    legacy = apply_soft_edge_refine(original, legacy, cfg)
    legacy = apply_soft_edge_tone_refine(original, legacy, cfg)
    legacy = apply_dark_halo_guard(original, legacy, cfg)
    legacy = apply_petal_edge_clarity(original, legacy, cfg)
    legacy = apply_petal_detail_generation(original, legacy, cfg, origin=(64, 128))
    legacy = apply_petal_texture_synthesis(original, legacy, cfg, origin=(64, 128))

    layered = apply_expression_refinement(original, restored, cfg, origin=(64, 128))

    assert np.allclose(layered, legacy, atol=1e-6)


def test_expression_head_returns_delta_and_confidence() -> None:
    original = torch.zeros(1, 3, 16, 16)
    restored = torch.ones(1, 3, 16, 16)
    maps = ExpressionMaps(
        defocus=np.full((16, 16), 0.25, dtype=np.float32),
        soft_edge=np.full((16, 16), 0.50, dtype=np.float32),
        petal=np.full((16, 16), 0.75, dtype=np.float32),
    )
    head = ExpressionRefinementHead(hidden_channels=8, blocks=2)

    inputs = build_expression_inputs(original, restored, maps)
    delta, confidence = head(inputs)

    assert inputs.shape == (1, 12, 16, 16)
    assert delta.shape == (1, 3, 16, 16)
    assert confidence.shape == (1, 1, 16, 16)
    assert float(confidence.detach().min()) >= 0.0
    assert float(confidence.detach().max()) <= 1.0


def test_expression_refinement_prototype_targets_soft_petal_regions() -> None:
    original = np.zeros((72, 96, 3), dtype=np.float32)
    original[:] = [0.18, 0.18, 0.18]
    original[12:60, 16:74] = [1.10, 0.42, 0.92]
    original[:, 78:] = [0.95, 0.95, 0.95]
    restored = original.copy()
    cfg = DeblurConfig(
        petal_texture_luma_min=0.25,
        petal_texture_pink_threshold=0.03,
        petal_texture_defocus_weight=0.0,
        petal_texture_soft_edge_weight=0.0,
        defocus_map_radius=6,
        defocus_map_percentile=80.0,
        soft_edge_refine_radius=2,
        expression_detail_amount=1.0,
        expression_detail_max_delta=0.03,
        expression_detail_scale=18.0,
        expression_detail_fine_scale=8.0,
        expression_detail_petal_weight=1.0,
        expression_detail_defocus_weight=0.0,
        expression_detail_soft_edge_weight=0.0,
        expression_detail_edge_suppression=0.45,
    )

    expressive = apply_expression_refinement(original, restored, cfg, origin=(128, 256))

    petal_delta = float(np.mean(np.abs(expressive[20:52, 24:64] - restored[20:52, 24:64])))
    neutral_delta = float(np.mean(np.abs(expressive[20:52, 80:92] - restored[20:52, 80:92])))

    assert expressive.dtype == np.float32
    assert float(expressive.max()) > 1.0
    assert petal_delta > 1e-4
    assert petal_delta > neutral_delta * 8.0


def test_expression_neutral_suppression_reduces_non_petal_response() -> None:
    original = np.zeros((72, 96, 3), dtype=np.float32)
    original[:] = [0.18, 0.18, 0.18]
    original[12:60, 16:74] = [1.10, 0.42, 0.92]
    original[:, 78:] = [0.82, 0.82, 0.82]
    restored = original.copy()

    base_cfg = dict(
        petal_texture_luma_min=0.25,
        petal_texture_pink_threshold=0.03,
        petal_texture_defocus_weight=0.0,
        petal_texture_soft_edge_weight=0.0,
        defocus_map_radius=6,
        defocus_map_percentile=80.0,
        soft_edge_refine_radius=2,
        expression_detail_amount=1.0,
        expression_detail_max_delta=0.03,
        expression_detail_scale=18.0,
        expression_detail_fine_scale=8.0,
        expression_detail_petal_weight=0.25,
        expression_detail_defocus_weight=0.8,
        expression_detail_soft_edge_weight=0.8,
        expression_detail_edge_suppression=0.45,
        expression_detail_petal_floor=0.2,
    )

    unsuppressed = apply_expression_refinement(
        original,
        restored,
        DeblurConfig(**base_cfg, expression_detail_neutral_suppression=0.0),
        origin=(128, 256),
    )
    suppressed = apply_expression_refinement(
        original,
        restored,
        DeblurConfig(**base_cfg, expression_detail_neutral_suppression=0.9),
        origin=(128, 256),
    )

    petal_unsupp = float(np.mean(np.abs(unsuppressed[20:52, 24:64] - restored[20:52, 24:64])))
    petal_supp = float(np.mean(np.abs(suppressed[20:52, 24:64] - restored[20:52, 24:64])))
    neutral_unsupp = float(np.mean(np.abs(unsuppressed[20:52, 80:92] - restored[20:52, 80:92])))
    neutral_supp = float(np.mean(np.abs(suppressed[20:52, 80:92] - restored[20:52, 80:92])))

    assert neutral_supp < neutral_unsupp * 0.45
    assert petal_supp > 0.0
    assert petal_supp > neutral_supp * 4.0
    assert petal_supp > petal_unsupp * 0.35


def test_detail_boost_preserves_float_hdr_range() -> None:
    image = np.zeros((32, 32, 3), dtype=np.float32)
    image[..., 0] = np.linspace(0.0, 2.0, image.shape[1], dtype=np.float32)
    image[10:22, 12:20] = 3.0

    output = apply_detail_boost(
        image,
        image.copy(),
        DeblurConfig(
            detail_boost_amount=0.8,
            detail_boost_radius=1,
            detail_boost_max_residual=0.5,
        ),
    )

    assert output.dtype == np.float32
    assert float(output.max()) > 1.0


def test_artifact_safe_stabilizer_limits_edge_residual() -> None:
    original = np.zeros((32, 32, 3), dtype=np.float32)
    original[:, 16:] = 1.0
    prediction = original.copy()
    prediction[:, 15:17] += 0.5

    plain = stabilize_prediction(original, prediction, DeblurConfig(residual_scale=1.0))
    safe = stabilize_prediction(
        original,
        prediction,
        DeblurConfig(
            residual_scale=1.0,
            artifact_safe=True,
            artifact_edge_suppression=0.8,
            artifact_highlight_suppression=0.0,
        ),
    )

    assert float(np.abs(safe - original).mean()) < float(np.abs(plain - original).mean())


def test_adaptive_residual_strength_preserves_hdr_and_targets_residual() -> None:
    original = np.zeros((48, 48, 3), dtype=np.float32)
    original[..., 0] = np.linspace(0.0, 2.0, original.shape[1], dtype=np.float32)
    prediction = original.copy()
    prediction[16:32, 16:32] += 0.10

    plain = stabilize_prediction(original, prediction, DeblurConfig(residual_scale=1.0))
    adaptive = stabilize_prediction(
        original,
        prediction,
        DeblurConfig(
            residual_scale=1.0,
            adaptive_residual_amount=0.3,
            adaptive_residual_radius=2,
            adaptive_residual_percentile=90.0,
            adaptive_residual_max_scale=1.3,
        ),
    )

    center_gain = float(np.mean(np.abs(adaptive[18:30, 18:30] - original[18:30, 18:30])))
    plain_gain = float(np.mean(np.abs(plain[18:30, 18:30] - original[18:30, 18:30])))
    quiet_gain = float(np.mean(np.abs(adaptive[:8, :8] - original[:8, :8])))

    assert adaptive.dtype == np.float32
    assert float(adaptive.max()) > 1.0
    assert center_gain > plain_gain
    assert quiet_gain == 0.0


def test_detail_boost_can_follow_model_residual_when_edges_are_soft() -> None:
    original = np.full((40, 40, 3), 0.4, dtype=np.float32)
    restored = original.copy()
    restored[14:26, 14:26, :] += 0.08
    restored[18:22, 18:22, :] += 0.05

    plain = apply_detail_boost(
        original,
        restored,
        DeblurConfig(detail_boost_amount=0.8, detail_boost_radius=2, detail_boost_threshold=0.5),
    )
    residual_weighted = apply_detail_boost(
        original,
        restored,
        DeblurConfig(
            detail_boost_amount=0.8,
            detail_boost_radius=2,
            detail_boost_threshold=0.5,
            detail_boost_residual_weight=1.0,
        ),
    )

    assert float(np.mean(np.abs(residual_weighted - restored))) > float(np.mean(np.abs(plain - restored)))


def test_adaptive_blur_weight_targets_soft_boundaries() -> None:
    original = np.zeros((64, 64, 3), dtype=np.float32)
    original[:, :32] = 0.25
    original[:, 32:] = 0.75
    for _ in range(3):
        original = (original + np.roll(original, 1, axis=1) + np.roll(original, -1, axis=1)) / 3.0
    prediction = original.copy()
    prediction[:, 28:36] += 0.04

    residual_only = stabilize_prediction(
        original,
        prediction,
        DeblurConfig(
            residual_scale=1.0,
            adaptive_residual_amount=0.25,
            adaptive_blur_weight=0.0,
            adaptive_residual_radius=2,
            adaptive_residual_percentile=90.0,
        ),
    )
    blur_weighted = stabilize_prediction(
        original,
        prediction,
        DeblurConfig(
            residual_scale=1.0,
            adaptive_residual_amount=0.25,
            adaptive_blur_weight=0.8,
            adaptive_blur_radius=3,
            adaptive_blur_percentile=85.0,
            adaptive_residual_radius=2,
            adaptive_residual_percentile=90.0,
        ),
    )

    boundary_residual = float(np.mean(np.abs(blur_weighted[:, 29:35] - original[:, 29:35])))
    residual_only_boundary = float(np.mean(np.abs(residual_only[:, 29:35] - original[:, 29:35])))
    flat_residual = float(np.mean(np.abs(blur_weighted[:, :8] - original[:, :8])))

    assert boundary_residual >= residual_only_boundary
    assert flat_residual == 0.0


def test_defocus_map_strength_targets_soft_broad_edges_and_preserves_hdr() -> None:
    x = np.arange(80, dtype=np.float32)
    edge = 0.2 + 1.2 / (1.0 + np.exp(-(x - 40.0) / 4.0))
    original = np.repeat(edge[None, :, None], 80, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    prediction = original.copy()
    prediction += 0.04

    plain = stabilize_prediction(original, prediction, DeblurConfig(residual_scale=1.0))
    mapped = stabilize_prediction(
        original,
        prediction,
        DeblurConfig(
            residual_scale=1.0,
            defocus_map_amount=0.5,
            defocus_map_radius=6,
            defocus_map_percentile=80.0,
            defocus_map_max_scale=1.4,
        ),
    )

    boundary_gain = float(np.mean(mapped[:, 34:46] - plain[:, 34:46]))
    flat_gain = float(np.mean(mapped[:, :12] - plain[:, :12]))

    assert mapped.dtype == np.float32
    assert float(mapped.max()) > 1.0
    assert boundary_gain > flat_gain


def test_defocus_map_can_guide_detail_boost_on_soft_edges() -> None:
    x = np.arange(80, dtype=np.float32)
    edge = 0.2 + 0.6 / (1.0 + np.exp(-(x - 40.0) / 4.0))
    original = np.repeat(edge[None, :, None], 80, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    restored = original.copy()
    restored[:, 34:46] += 0.03

    plain = apply_detail_boost(
        original,
        restored,
        DeblurConfig(detail_boost_amount=0.7, detail_boost_radius=2, detail_boost_threshold=10.0),
    )
    mapped = apply_detail_boost(
        original,
        restored,
        DeblurConfig(
            detail_boost_amount=0.7,
            detail_boost_radius=2,
            detail_boost_threshold=10.0,
            defocus_map_detail_weight=1.0,
            defocus_map_radius=6,
            defocus_map_percentile=80.0,
        ),
    )

    assert float(np.mean(np.abs(mapped[:, 34:46] - restored[:, 34:46]))) > float(
        np.mean(np.abs(plain[:, 34:46] - restored[:, 34:46]))
    )


def test_defocus_activity_map_is_public_and_targets_soft_edges() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.1 + 1.4 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    image = np.repeat(edge[None, :, None], 64, axis=0)
    image = np.repeat(image, 3, axis=2).astype(np.float32)

    activity = defocus_activity_map(image, DeblurConfig(defocus_map_radius=7, defocus_map_percentile=80.0))

    assert activity.shape == image.shape[:2]
    assert activity.dtype == np.float32
    assert float(activity[:, 40:56].mean()) > float(activity[:, :12].mean())


def test_local_contrast_boost_is_guided_and_preserves_hdr() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.1 + 1.4 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    restored = original.copy()
    restored[:, 42:54] += 0.03

    plain = apply_local_contrast_boost(
        original,
        restored,
        DeblurConfig(local_contrast_amount=0.5, local_contrast_radius=6),
    )
    guided = apply_local_contrast_boost(
        original,
        restored,
        DeblurConfig(
            local_contrast_amount=0.5,
            local_contrast_radius=6,
            local_contrast_max_residual=0.08,
            local_contrast_defocus_weight=1.0,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )

    guided_boundary = float(np.mean(np.abs(guided[:, 42:54] - restored[:, 42:54])))
    plain_flat = float(np.mean(np.abs(plain[:, :12] - restored[:, :12])))
    guided_flat = float(np.mean(np.abs(guided[:, :12] - restored[:, :12])))

    assert guided.dtype == np.float32
    assert float(guided.max()) > 1.0
    assert guided_boundary > guided_flat
    assert guided_flat < plain_flat


def test_soft_edge_refine_targets_blurred_edges_and_preserves_hdr() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.15 + 1.5 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    restored = original.copy()
    restored[:, 44:52] += 0.03

    refined = apply_soft_edge_refine(
        original,
        restored,
        DeblurConfig(
            soft_edge_refine_amount=0.7,
            soft_edge_refine_radius=2,
            soft_edge_refine_max_residual=0.05,
            soft_edge_refine_defocus_weight=0.5,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )

    boundary_delta = float(np.mean(np.abs(refined[:, 42:54] - restored[:, 42:54])))
    flat_delta = float(np.mean(np.abs(refined[:, :12] - restored[:, :12])))

    assert refined.dtype == np.float32
    assert float(refined.max()) > 1.0
    assert boundary_delta > flat_delta


def test_detail_boost_soft_edge_suppression_reduces_broad_edge_boost() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.12 + 1.5 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    restored = original.copy()

    plain = apply_detail_boost(
        original,
        restored,
        DeblurConfig(
            detail_boost_amount=1.0,
            detail_boost_radius=2,
            detail_boost_threshold=0.05,
            detail_boost_soft_edge_suppression=0.0,
        ),
    )
    suppressed = apply_detail_boost(
        original,
        restored,
        DeblurConfig(
            detail_boost_amount=1.0,
            detail_boost_radius=2,
            detail_boost_threshold=0.05,
            detail_boost_soft_edge_suppression=0.85,
            soft_edge_refine_radius=2,
        ),
    )

    plain_delta = float(np.mean(np.abs(plain[:, 42:54] - restored[:, 42:54])))
    suppressed_delta = float(np.mean(np.abs(suppressed[:, 42:54] - restored[:, 42:54])))

    assert suppressed.dtype == np.float32
    assert float(suppressed.max()) > 1.0
    assert suppressed_delta < plain_delta


def test_soft_edge_refine_halo_suppression_reduces_dark_side_overshoot() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.15 + 1.5 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    restored = original.copy()

    plain = apply_soft_edge_refine(
        original,
        restored,
        DeblurConfig(
            soft_edge_refine_amount=1.0,
            soft_edge_refine_radius=2,
            soft_edge_refine_max_residual=0.06,
            soft_edge_refine_defocus_weight=0.5,
            soft_edge_refine_halo_suppression=0.0,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )
    suppressed = apply_soft_edge_refine(
        original,
        restored,
        DeblurConfig(
            soft_edge_refine_amount=1.0,
            soft_edge_refine_radius=2,
            soft_edge_refine_max_residual=0.06,
            soft_edge_refine_defocus_weight=0.5,
            soft_edge_refine_halo_suppression=0.8,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )

    plain_dark_drop = float(np.mean(np.maximum(restored[:, 38:46] - plain[:, 38:46], 0.0)))
    suppressed_dark_drop = float(np.mean(np.maximum(restored[:, 38:46] - suppressed[:, 38:46], 0.0)))

    assert suppressed.dtype == np.float32
    assert float(suppressed.max()) > 1.0
    assert suppressed_dark_drop < plain_dark_drop


def test_soft_edge_tone_refine_is_luma_guided_and_preserves_hdr() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.15 + 1.5 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    original[..., 0] *= 1.05
    original[..., 2] *= 0.92

    refined = apply_soft_edge_tone_refine(
        original,
        original.copy(),
        DeblurConfig(
            soft_edge_tone_amount=0.25,
            soft_edge_tone_radius=3,
            soft_edge_tone_max_delta=0.04,
            soft_edge_tone_defocus_weight=0.4,
            soft_edge_tone_halo_suppression=0.6,
            soft_edge_refine_radius=2,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )

    boundary_delta = float(np.mean(np.abs(refined[:, 42:54] - original[:, 42:54])))
    flat_delta = float(np.mean(np.abs(refined[:, :12] - original[:, :12])))
    red_blue_before = float(np.mean(original[:, 42:54, 0] / np.maximum(original[:, 42:54, 2], 1e-6)))
    red_blue_after = float(np.mean(refined[:, 42:54, 0] / np.maximum(refined[:, 42:54, 2], 1e-6)))

    assert refined.dtype == np.float32
    assert float(refined.max()) > 1.0
    assert boundary_delta > flat_delta
    assert abs(red_blue_after - red_blue_before) < 0.02


def test_dark_halo_guard_restores_excess_edge_darken_and_preserves_hdr() -> None:
    x = np.arange(96, dtype=np.float32)
    edge = 0.12 + 1.6 / (1.0 + np.exp(-(x - 48.0) / 5.0))
    original = np.repeat(edge[None, :, None], 64, axis=0)
    original = np.repeat(original, 3, axis=2).astype(np.float32)
    original[..., 1] *= 1.08
    restored = original.copy()
    restored[:, 38:46] -= 0.08
    restored[:, 56:64] -= 0.02

    guarded = apply_dark_halo_guard(
        original,
        restored,
        DeblurConfig(
            dark_halo_guard_amount=1.0,
            dark_halo_guard_max_darken=0.015,
            dark_halo_guard_radius=2,
            dark_halo_guard_defocus_weight=0.4,
            soft_edge_refine_radius=2,
            defocus_map_radius=7,
            defocus_map_percentile=80.0,
        ),
    )

    guarded_dark_drop = float(np.mean(np.maximum(original[:, 38:46] - guarded[:, 38:46], 0.0)))
    restored_dark_drop = float(np.mean(np.maximum(original[:, 38:46] - restored[:, 38:46], 0.0)))

    assert guarded.dtype == np.float32
    assert float(guarded.max()) > 1.0
    assert guarded_dark_drop < restored_dark_drop
    assert float(np.max(guarded)) <= float(np.max(original)) * 1.20


def test_petal_texture_synthesis_targets_pink_soft_regions_and_preserves_hdr() -> None:
    original = np.zeros((72, 96, 3), dtype=np.float32)
    original[:] = [0.18, 0.18, 0.18]
    original[12:60, 16:74] = [1.08, 0.42, 0.92]
    original[:, 78:] = [0.95, 0.95, 0.95]
    restored = original.copy()

    synthesized = apply_petal_texture_synthesis(
        original,
        restored,
        DeblurConfig(
            petal_texture_amount=0.9,
            petal_texture_max_delta=0.030,
            petal_texture_spacing=9.0,
            petal_texture_luma_min=0.25,
            petal_texture_pink_threshold=0.03,
            petal_texture_defocus_weight=0.0,
            petal_texture_soft_edge_weight=0.0,
        ),
        origin=(128, 256),
    )

    petal_delta = float(np.mean(np.abs(synthesized[20:52, 24:64] - restored[20:52, 24:64])))
    neutral_delta = float(np.mean(np.abs(synthesized[20:52, 80:92] - restored[20:52, 80:92])))

    assert synthesized.dtype == np.float32
    assert float(synthesized.max()) > 1.0
    assert petal_delta > neutral_delta * 8.0
    assert neutral_delta < 1e-4


def test_petal_texture_synthesis_is_stable_across_tile_origins() -> None:
    original = np.zeros((64, 96, 3), dtype=np.float32)
    original[:] = [1.05, 0.42, 0.90]
    restored = original.copy()
    cfg = DeblurConfig(
        petal_texture_amount=1.0,
        petal_texture_max_delta=0.025,
        petal_texture_spacing=9.0,
        petal_texture_luma_min=0.25,
        petal_texture_pink_threshold=0.03,
        petal_texture_defocus_weight=0.0,
        petal_texture_soft_edge_weight=0.0,
    )

    full = apply_petal_texture_synthesis(original, restored, cfg, origin=(128, 256))
    tile = apply_petal_texture_synthesis(
        original[:, 32:72],
        restored[:, 32:72],
        cfg,
        origin=(128 + 32, 256),
    )

    assert np.allclose(full[:, 32:72], tile, atol=1e-6)


def test_petal_edge_clarity_changes_pink_edges_more_than_neutral_regions() -> None:
    x = np.linspace(0.0, 1.0, 96, dtype=np.float32)
    edge = 0.42 + 0.58 * (1.0 / (1.0 + np.exp(-(x - 0.50) * 10.0)))
    original = np.zeros((72, 96, 3), dtype=np.float32)
    original[:] = [0.18, 0.18, 0.18]
    original[:, :, 0] = edge[None, :] * 1.05
    original[:, :, 1] = edge[None, :] * 0.42
    original[:, :, 2] = edge[None, :] * 0.90
    original[:, 80:] = [0.85, 0.85, 0.85]
    restored = original.copy()

    clarified = apply_petal_edge_clarity(
        original,
        restored,
        DeblurConfig(
            petal_edge_clarity_amount=1.0,
            petal_edge_clarity_max_delta=0.04,
            petal_texture_luma_min=0.25,
            petal_texture_pink_threshold=0.03,
            petal_texture_defocus_weight=0.0,
            petal_texture_soft_edge_weight=0.0,
            petal_edge_clarity_soft_edge_weight=1.0,
            soft_edge_refine_radius=2,
        ),
    )

    petal_delta = float(np.mean(np.abs(clarified[:, 36:60] - restored[:, 36:60])))
    neutral_delta = float(np.mean(np.abs(clarified[:, 90:95] - restored[:, 90:95])))

    assert clarified.dtype == np.float32
    assert float(clarified.max()) > 1.0
    assert petal_delta > 1e-5
    assert neutral_delta < petal_delta * 0.10


def test_petal_detail_generation_targets_pink_soft_regions_and_preserves_hdr() -> None:
    original = np.zeros((72, 96, 3), dtype=np.float32)
    original[:] = [0.18, 0.18, 0.18]
    original[12:60, 16:74] = [1.12, 0.44, 0.94]
    original[:, 78:] = [0.95, 0.95, 0.95]
    restored = original.copy()

    generated = apply_petal_detail_generation(
        original,
        restored,
        DeblurConfig(
            petal_detail_amount=1.0,
            petal_detail_max_delta=0.05,
            petal_detail_scale=14.0,
            petal_detail_fine_scale=5.0,
            petal_texture_luma_min=0.25,
            petal_texture_pink_threshold=0.03,
            petal_texture_defocus_weight=0.0,
            petal_texture_soft_edge_weight=0.0,
            defocus_map_radius=6,
            defocus_map_percentile=80.0,
            soft_edge_refine_radius=2,
        ),
        origin=(96, 192),
    )

    petal_delta = float(np.mean(np.abs(generated[20:52, 24:64] - restored[20:52, 24:64])))
    neutral_delta = float(np.mean(np.abs(generated[20:52, 80:92] - restored[20:52, 80:92])))

    assert generated.dtype == np.float32
    assert float(generated.max()) > 1.0
    assert petal_delta > 1e-4
    assert petal_delta > neutral_delta * 8.0
    assert neutral_delta < 1e-4


def test_petal_detail_generation_is_stable_across_tile_origins() -> None:
    original = np.zeros((64, 96, 3), dtype=np.float32)
    original[:] = [1.10, 0.42, 0.90]
    restored = original.copy()
    cfg = DeblurConfig(
        petal_detail_amount=1.0,
        petal_detail_max_delta=0.05,
        petal_detail_scale=14.0,
        petal_detail_fine_scale=5.0,
        petal_texture_luma_min=0.25,
        petal_texture_pink_threshold=0.03,
        petal_texture_defocus_weight=0.0,
        petal_texture_soft_edge_weight=0.0,
        defocus_map_radius=6,
        defocus_map_percentile=80.0,
    )

    full = apply_petal_detail_generation(original, restored, cfg, origin=(128, 256))
    tile = apply_petal_detail_generation(
        original[:, 32:72],
        restored[:, 32:72],
        cfg,
        origin=(128 + 32, 256),
    )

    assert np.allclose(full[:, 32:72], tile, atol=1e-6)
