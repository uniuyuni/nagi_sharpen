# nagi_sharpen

`nagi_sharpen` is a memory-bounded, tiled defocus / soft-focus restoration tool built on PyTorch. It sharpens out-of-focus photos of arbitrary resolution by running a small restoration model tile-by-tile with overlap blending and a whole-image reference guide, so large source photos can be processed without holding the full image in GPU/accelerator memory.

Key pieces:

- A compact CNN restoration model (`nagi_sharpen.models`) with curated checkpoints distributed via [Hugging Face](https://huggingface.co/uniuyuni/nagi_sharpen) (see [Model checkpoints](#model-checkpoints)).
- A tiled inference pipeline (`nagi_sharpen.tile_inference.DeblurPipeline`) that handles tiling, blending, color-transfer, and a set of optional inference-time refinements (detail boost, local contrast, defocus-map gating, petal/edge presets, etc.).
- Named presets (`nagi_sharpen.presets`) that bundle a checkpoint with a tuned `DeblurConfig`.
- A blur-detection heuristic (`nagi_sharpen.blur_detection`) for quickly triaging whether a photo needs restoration.

See [docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) for the current recommended presets and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the training history behind them.

## Setup

Requirements: Python 3.10+ and PyTorch 2.0+.

With [pixi](https://pixi.sh) (recommended — manages the Python env and tasks together):

```bash
pixi install
pixi run test
```

With plain pip:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[fastio]"  # pyvips for faster large-image I/O
pip install -e ".[vision]"  # opencv-python for extra blur-metric backends
pip install -e ".[data]"    # datasets/huggingface-hub/tqdm for dataset download tools
pip install -e ".[test]"    # pytest
```

## Model checkpoints

The trained weights are **not** in this repository — they live on the Hugging Face Hub at
[uniuyuni/nagi_sharpen](https://huggingface.co/uniuyuni/nagi_sharpen). Download them into
`nagi_sharpen/checkpoints/` before running any command that needs a model:

```bash
pip install huggingface-hub  # or: pip install -e ".[data]"
hf download uniuyuni/nagi_sharpen --include "*.pt" --local-dir nagi_sharpen/checkpoints
```

Or from Python:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "uniuyuni/nagi_sharpen",
    allow_patterns=["*.pt", "MANIFEST.json"],
    local_dir="nagi_sharpen/checkpoints",
)
```

To fetch only the recommended checkpoint instead of all of them (~103 MB total):

```bash
hf download uniuyuni/nagi_sharpen nagi_sharpen_stage15_guarded_refine.pt \
    --local-dir nagi_sharpen/checkpoints
```

`MANIFEST.json` in that repository describes what each checkpoint is for, and
[docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) maps them to the named presets.

## Command-line usage

The package installs a `nagi-sharpen` console script, or run it as a module with `python -m nagi_sharpen`:

```bash
nagi-sharpen <command> ...
# equivalent to:
pixi run python -m nagi_sharpen <command> ...
```

Subcommands:

| Command | Purpose |
| --- | --- |
| `detect` | Detect blur in a photo and print a JSON blur report. |
| `deblur` | Restore soft-focus / defocus blur with tiled PyTorch inference. |
| `train` | Train a defocus restoration model from synthetic or paired data. |
| `evaluate` | Evaluate PSNR on RealBlur or custom paired data. |
| `inspect` | Inspect a large image without ground truth. |

Run `nagi-sharpen <command> --help` for the full flag list of any subcommand.

Detect blur:

```bash
pixi run python -m nagi_sharpen detect samples/DSCF3093.JPG --sample-max-size 512
```

Restore a photo with a named preset:

```bash
pixi run python -m nagi_sharpen deblur samples/DSCF3093.JPG outputs/preview.jpg \
  --preset stage15 \
  --output-transfer srgb
```

`stage15` is the current default recommendation for general photos; `stage15-petal-natural` is an opt-in variant tuned for flowers / soft petal edges. See [docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) for the full preset list, including stronger visual-review-only and experimental presets.

Additional tools are exposed as console scripts or via `python -m`:

```bash
nagi-sharpen-download dpdd data/DPDD --splits train val test        # dataset export, see docs/DATASETS.md
nagi-sharpen-evaluate data/DPDD --dataset dpdd --split validation    # paired PSNR evaluation
nagi-sharpen-inspect photo.jpg --output-dir reports/inspect          # diagnostics without ground truth
nagi-sharpen-select-checkpoints data/DPDD --weights ckpt1.pt ckpt2.pt  # rank checkpoints by pipeline validation
nagi-sharpen-contact-sheet input.jpg output.jpg                     # safe/strong comparison sheet
pixi run python -m nagi_sharpen.tools.preset_compare input.jpg output.jpg --preset stage15 --preset stage15-petal-natural
pixi run python -m nagi_sharpen.tools.evaluate_synthetic_defocus --help
```

## Library / API usage

Quick blur check:

```python
from nagi_sharpen import detect_blur

report = detect_blur("photo.jpg", sample_max_size=2048)
print(report.blur_score, report.is_blurry)
```

Restore a file with a named preset:

```python
from nagi_sharpen.presets import load_preset
from nagi_sharpen.tile_inference import DeblurPipeline

config, weights = load_preset("stage15")
pipeline = DeblurPipeline(config)
report = pipeline.run("photo.jpg", "restored.jpg", weights=weights)
```

Restore a file with a manually built config instead of a preset:

```python
from nagi_sharpen import DeblurConfig, DeblurPipeline

config = DeblurConfig(device="auto", input_transfer="srgb", output_transfer="srgb")
pipeline = DeblurPipeline(config)
pipeline.run(
    "photo.jpg",
    "restored.jpg",
    weights="nagi_sharpen/checkpoints/nagi_sharpen_stage15_guarded_refine.pt",
)
```

Restore an in-memory `float32` array (e.g. for a Linear/HDR pipeline) instead of files, using `run_array()`:

```python
import numpy as np
from nagi_sharpen import DeblurConfig, DeblurPipeline

config = DeblurConfig(input_transfer="linear", output_transfer="linear")
pipeline = DeblurPipeline(config)
restored: np.ndarray = pipeline.run_array(linear_rgb_float32, weights="path/to/checkpoint.pt")
```

`input_transfer` / `output_transfer` accept `"srgb"` or `"linear"` and control gamma decode/encode around the model; use `"linear"` on both ends for float32/Linear/HDR data, or `"srgb"` when reading/writing standard 8-bit sRGB image files.

`DeblurConfig` also exposes tiling controls (`tile_size`, `overlap`, `context`, `device`, `gpu_memory_mb`) and a large set of optional inference-time refinements (`detail_boost_*`, `local_contrast_*`, `defocus_map_*`, `petal_*`, `expression_detail_*`, etc.) — see `nagi_sharpen/tile_inference.py` for the full field list, or start from a preset via `load_preset()` and override individual fields with `dataclasses.replace()`.

## Development

```bash
pixi install
pixi run compile
pixi run test
pixi run check-mps
```

## Further documentation

- [docs/NATURAL_PRESETS.md](docs/NATURAL_PRESETS.md) — current recommended presets.
- [docs/DATASETS.md](docs/DATASETS.md) — DPDD dataset export and training entry points.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — training/experiment history behind each stage.
- [docs/ARTIFACTS.md](docs/ARTIFACTS.md) / [docs/CLEANUP_CANDIDATES.md](docs/CLEANUP_CANDIDATES.md) — generated-artifact layout and retention notes.
- [README_JA.md](README_JA.md) — Japanese translation of this document.

## License

Licensed under the [Apache License 2.0](LICENSE). Commercial use is permitted, for both
the source code and the released checkpoints.

### Acknowledgements

The checkpoints were trained on the **DPDD** dataset (Abuolaim & Brown, *Defocus Deblurring
Using Dual-Pixel Data*, ECCV 2020), which is released under the MIT License, and on
synthetic defocus generated from its sharp targets. If you use this project in research,
please also cite the DPDD paper:

```bibtex
@inproceedings{abuolaim2020defocus,
  title     = {Defocus Deblurring Using Dual-Pixel Data},
  author    = {Abuolaim, Abdullah and Brown, Michael S.},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2020}
}
```
