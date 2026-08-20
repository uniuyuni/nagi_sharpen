# Datasets

This project now treats defocus removal as the main target. Use paired defocus datasets first, and keep synthetic blur only as an auxiliary regularizer.

## Recommended order

1. DPDD
   - Main training source for real defocus deblurring.
   - Official project: https://github.com/Abdullah-Abuolaim/defocus-deblurring-dual-pixel
   - Hugging Face mirror used by the downloader: https://huggingface.co/datasets/JacobLinCool/DPDD
2. RealDOF
   - Small high-resolution real defocus set. Useful for validation and visual checks.
   - Dataset index: https://paperswithcode.com/dataset/realdof
3. iDFD
   - Useful later if we need more varied defocus data.
   - Zenodo record: https://zenodo.org/records/8182981

## DPDD bulk export

Install the optional dataset tools:

```bash
pixi install
```

Smoke test the Hugging Face connection without writing images:

```bash
pixi run python -m nagi_sharpen.tools.download_datasets dpdd data/DPDD \
  --cache-dir data/.hf_cache/DPDD \
  --splits train \
  --limit 2 \
  --dry-run
```

The default method reads DPDD metadata and downloads PNG files one by one from the Hub. This is slower than a single large archive on a fast line, but it is safer on an unstable or slow connection because `--skip-existing` and the Hugging Face cache let the command resume.

Export a tiny local subset:

```bash
pixi run python -m nagi_sharpen.tools.download_datasets dpdd data/DPDD \
  --cache-dir data/.hf_cache/DPDD \
  --splits train val \
  --limit 2 \
  --skip-existing
```

Export the full dataset when disk and network are ready:

```bash
pixi run python -m nagi_sharpen.tools.download_datasets dpdd data/DPDD \
  --cache-dir data/.hf_cache/DPDD \
  --splits train val test \
  --skip-existing
```

The export layout is:

```text
data/DPDD/
  train_c/source/*.png
  train_c/target/*.png
  val_c/source/*.png
  val_c/target/*.png
  test_c/source/*.png
  test_c/target/*.png
  pairs_train_c.txt
  pairs_val_c.txt
  manifest.json
```

## Quick validation after export

```bash
pixi run python -m nagi_sharpen.evaluate data/DPDD \
  --dataset dpdd \
  --split validation \
  --weights nagi_sharpen/checkpoints/nagi_sharpen_stage4.pt \
  --max-images 2 \
  --crop-size 256 \
  --device cpu \
  --csv reports/dpdd_smoke.csv \
  --json reports/dpdd_smoke.json
```

## Training entry point

Do not start this while another MPS/GPU job is busy:

```bash
pixi run python -m nagi_sharpen.train data/DPDD checkpoints/nagi_sharpen_stage5_dpdd.pt \
  --dataset dpdd \
  --split train \
  --resume nagi_sharpen/checkpoints/nagi_sharpen_stage4.pt \
  --epochs 1 \
  --steps-per-epoch 1000 \
  --batch-size 2 \
  --crop-size 256 \
  --device mps \
  --identity-prob 0.10
```
