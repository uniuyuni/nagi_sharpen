from __future__ import annotations

import json
from pathlib import Path

from .tile_inference import DeblurConfig


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage4.json"
DPDD_GUARD_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage5_dpdd_guard.json"
DPDD_VISUAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage5_visual.json"
STAGE9_VISUAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage9_visual.json"
STAGE9_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage9_strong.json"
STAGE11_VISUAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage11_visual.json"
STAGE11_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage11_strong.json"
STAGE12_VISUAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage12_visual.json"
STAGE12_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage12_strong.json"
STAGE13_VISUAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_visual.json"
STAGE13_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_strong.json"
STAGE13_ADAPTIVE_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_adaptive.json"
STAGE13_ADAPTIVE_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_adaptive_strong.json"
STAGE13_DEFOCUS_MAP_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_defocus_map.json"
STAGE13_DEFOCUS_MAP_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage13_defocus_map_strong.json"
STAGE14_BALANCED_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage14_balanced.json"
STAGE14_PIPELINE500_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage14_pipeline500.json"
STAGE15_GUARDED_REFINE_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage15_guarded_refine.json"
STAGE15_STRONG_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage15_strong.json"
STAGE15_PETAL_GENERATE_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage15_petal_generate.json"
STAGE15_PETAL_NATURAL_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage15_petal_natural.json"
STAGE15_PETAL_VIVID_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage15_petal_vivid.json"
STAGE16_PETAL_GENERATIVE_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage16_petal_generative.json"
STAGE17_PETAL_EXPRESSIVE_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage17_petal_expressive.json"
STAGE18_PETAL_FOCUSED_CONFIG = PACKAGE_ROOT / "configs" / "defocus_restoration_stage18_petal_focused.json"
DEFAULT_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage4.pt"
DPDD_GUARD_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage5_dpdd_guard.pt"
STAGE9_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage9_multiscale384.pt"
STAGE11_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage11_realistic.pt"
STAGE12_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage12_realistic384.pt"
STAGE13_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage13_largeblur384.pt"
STAGE14_BALANCED_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage14_balanced_long.pt"
STAGE14_PIPELINE500_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage14_pipeline500.pt"
STAGE15_GUARDED_REFINE_CHECKPOINT = PACKAGE_ROOT / "checkpoints" / "nagi_sharpen_stage15_guarded_refine.pt"


PRESET_CONFIGS = {
    "stage4": DEFAULT_CONFIG,
    "stage5": DPDD_GUARD_CONFIG,
    "dpdd-guard": DPDD_GUARD_CONFIG,
    "stage5-visual": DPDD_VISUAL_CONFIG,
    "visual": DPDD_VISUAL_CONFIG,
    "stage9": STAGE9_VISUAL_CONFIG,
    "stage9-visual": STAGE9_VISUAL_CONFIG,
    "stage9-strong": STAGE9_STRONG_CONFIG,
    "stage11": STAGE11_VISUAL_CONFIG,
    "stage11-visual": STAGE11_VISUAL_CONFIG,
    "stage11-strong": STAGE11_STRONG_CONFIG,
    "stage12": STAGE12_VISUAL_CONFIG,
    "stage12-visual": STAGE12_VISUAL_CONFIG,
    "stage12-strong": STAGE12_STRONG_CONFIG,
    "stage13": STAGE13_VISUAL_CONFIG,
    "stage13-visual": STAGE13_VISUAL_CONFIG,
    "stage13-strong": STAGE13_STRONG_CONFIG,
    "stage13-adaptive": STAGE13_ADAPTIVE_CONFIG,
    "stage13-adaptive-strong": STAGE13_ADAPTIVE_STRONG_CONFIG,
    "stage13-defocus-map": STAGE13_DEFOCUS_MAP_CONFIG,
    "stage13-defocus-map-strong": STAGE13_DEFOCUS_MAP_STRONG_CONFIG,
    "stage14": STAGE14_BALANCED_CONFIG,
    "stage14-balanced": STAGE14_BALANCED_CONFIG,
    "stage14-pipeline500": STAGE14_PIPELINE500_CONFIG,
    "stage14-strong-preview": STAGE14_PIPELINE500_CONFIG,
    "stage15": STAGE15_GUARDED_REFINE_CONFIG,
    "stage15-guarded": STAGE15_GUARDED_REFINE_CONFIG,
    "stage15-guarded-refine": STAGE15_GUARDED_REFINE_CONFIG,
    "stage15-strong": STAGE15_STRONG_CONFIG,
    "stage15-visual-strong": STAGE15_STRONG_CONFIG,
    "stage15-petal-generate": STAGE15_PETAL_GENERATE_CONFIG,
    "stage15-petal": STAGE15_PETAL_GENERATE_CONFIG,
    "stage15-petal-natural": STAGE15_PETAL_NATURAL_CONFIG,
    "stage15-petal-edge": STAGE15_PETAL_NATURAL_CONFIG,
    "stage15-petal-vivid": STAGE15_PETAL_VIVID_CONFIG,
    "stage15-petal-strong-natural": STAGE15_PETAL_VIVID_CONFIG,
    "stage16-petal-generative": STAGE16_PETAL_GENERATIVE_CONFIG,
    "stage17-petal-expressive": STAGE17_PETAL_EXPRESSIVE_CONFIG,
    "stage17-expressive": STAGE17_PETAL_EXPRESSIVE_CONFIG,
    "stage18-petal-focused": STAGE18_PETAL_FOCUSED_CONFIG,
    "stage18-focused": STAGE18_PETAL_FOCUSED_CONFIG,
}


def resolve_preset_path(preset: str | Path) -> Path:
    preset_path = Path(preset)
    if preset_path.exists():
        return preset_path
    key = str(preset).lower()
    if key in PRESET_CONFIGS:
        return PRESET_CONFIGS[key]
    raise ValueError(f"unknown preset: {preset}")


def load_preset(path_or_name: str | Path) -> tuple[DeblurConfig, Path | None]:
    path = resolve_preset_path(path_or_name)
    payload = json.loads(path.read_text())
    inference = dict(payload.get("inference", {}))
    checkpoint = payload.get("checkpoint")
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = PACKAGE_ROOT.parent / checkpoint_path
    else:
        checkpoint_path = None

    key_map = {
        "preserve_file_color_space": "convert_to_srgb",
    }
    if "preserve_file_color_space" in inference:
        inference["convert_to_srgb"] = not bool(inference.pop("preserve_file_color_space"))
    for old_key in key_map:
        inference.pop(old_key, None)

    valid_fields = set(DeblurConfig.__dataclass_fields__)
    config_kwargs = {key: value for key, value in inference.items() if key in valid_fields}
    return DeblurConfig(**config_kwargs), checkpoint_path


__all__ = [
    "DEFAULT_CHECKPOINT",
    "DEFAULT_CONFIG",
    "DPDD_GUARD_CHECKPOINT",
    "DPDD_GUARD_CONFIG",
    "DPDD_VISUAL_CONFIG",
    "PACKAGE_ROOT",
    "PRESET_CONFIGS",
    "STAGE9_CHECKPOINT",
    "STAGE9_STRONG_CONFIG",
    "STAGE9_VISUAL_CONFIG",
    "STAGE11_CHECKPOINT",
    "STAGE11_STRONG_CONFIG",
    "STAGE11_VISUAL_CONFIG",
    "STAGE12_CHECKPOINT",
    "STAGE12_STRONG_CONFIG",
    "STAGE12_VISUAL_CONFIG",
    "STAGE13_CHECKPOINT",
    "STAGE13_ADAPTIVE_CONFIG",
    "STAGE13_ADAPTIVE_STRONG_CONFIG",
    "STAGE13_DEFOCUS_MAP_CONFIG",
    "STAGE13_DEFOCUS_MAP_STRONG_CONFIG",
    "STAGE13_STRONG_CONFIG",
    "STAGE13_VISUAL_CONFIG",
    "STAGE14_BALANCED_CHECKPOINT",
    "STAGE14_BALANCED_CONFIG",
    "STAGE14_PIPELINE500_CHECKPOINT",
    "STAGE14_PIPELINE500_CONFIG",
    "STAGE15_GUARDED_REFINE_CHECKPOINT",
    "STAGE15_GUARDED_REFINE_CONFIG",
    "STAGE15_PETAL_GENERATE_CONFIG",
    "STAGE15_PETAL_NATURAL_CONFIG",
    "STAGE15_PETAL_VIVID_CONFIG",
    "STAGE15_STRONG_CONFIG",
    "STAGE16_PETAL_GENERATIVE_CONFIG",
    "STAGE17_PETAL_EXPRESSIVE_CONFIG",
    "load_preset",
    "resolve_preset_path",
]
