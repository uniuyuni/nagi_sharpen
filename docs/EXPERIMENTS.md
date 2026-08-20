# Experiments

This file is a historical lab notebook. Older checkpoint and report paths shown
below may refer to artifacts that were intentionally cleaned up after the
current inference path was finalized.

## DPDD Stage5 Smoke

Date: 2026-06-01

Dataset:

- DPDD combined view exported to `data/DPDD`
- Train: 350 pairs
- Validation: 74 pairs
- Test: 76 pairs

Baseline checkpoint:

- `nagi_sharpen/checkpoints/nagi_sharpen_stage4.pt`

Current candidate:

- `nagi_sharpen/checkpoints/nagi_sharpen_stage5_dpdd_guard.pt`

Training path:

1. Fine-tuned stage4 on DPDD train for 200 optimizer steps.
2. Continued from the 200-step checkpoint with low LR and identity-heavy guard training for 100 optimizer steps.

Important finding:

- Plain longer fine-tuning can improve many blurred crops while damaging already-good/high-PSNR crops.
- Identity-heavy guard training improved mean PSNR and reduced that failure mode.
- Reference/artifact-safe inference is still conservative and reduces the measured gain.

Validation results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage4 | reference + artifact-safe | 256 | 74 | +0.0158 dB | +0.0055 dB | 56 |
| stage5 smoke 200 | direct model | 256 | 74 | +0.0540 dB | +0.0931 dB | 54 |
| stage5 smoke 300 | direct model | 256 | 74 | -0.0242 dB | +0.2416 dB | 51 |
| stage5 guard100 | direct model | 256 | 74 | +0.1357 dB | +0.1830 dB | 56 |
| stage5 guard100 | reference + artifact-safe | 256 | 74 | +0.0722 dB | +0.0375 dB | 55 |
| stage5 guard200 | direct model | 256 | 74 | +0.1765 dB | +0.1810 dB | 54 |
| stage5 guard200 | reference + artifact-safe | 256 | 74 | +0.0960 dB | +0.0388 dB | 55 |
| stage5 valaware100 best | direct model | 256 | 74 | +0.1816 dB | +0.1765 dB | 54 |
| stage5 valaware100 best | reference + artifact-safe | 256 | 74 | +0.0973 dB | +0.0389 dB | 55 |
| stage5 visual | reference + artifact-safe + detail boost | 256 | 74 | +0.0202 dB | +0.0492 dB | 43 |
| stage4 | reference + artifact-safe | 512 | 20 | +0.0105 dB | +0.0029 dB | 14 |
| stage5 guard100 | reference + artifact-safe | 512 | 20 | +0.0598 dB | +0.0134 dB | 16 |
| stage5 guard200 | reference + artifact-safe | 512 | 20 | +0.0824 dB | +0.0182 dB | 16 |
| stage5 valaware100 best | reference + artifact-safe | 512 | 20 | +0.1064 dB | +0.0566 dB | 17 |

Next direction:

- Validation-aware training has been added to `nagi_sharpen.train`.
  Use `--val-data`, `--validate-every-steps`, and `--best-output` to select the checkpoint with the best validation PSNR delta automatically.
- Make the defocus inference preset less conservative than the old motion/blur-safe preset, while keeping a safe mode for already-sharp regions.
- Evaluate on larger crops and visual contact sheets before making stage5 the default.

Validation-aware smoke:

```bash
pixi run python -m nagi_sharpen.train data/DPDD outputs/checkpoints/nagi_sharpen_valaware_smoke.pt \
  --dataset dpdd --split train \
  --resume outputs/checkpoints/nagi_sharpen_stage5_dpdd_guard200.pt \
  --epochs 1 --steps-per-epoch 20 --batch-size 2 --crop-size 128 --device mps \
  --identity-prob 0.3 --gradient-loss-weight 0.04 --lr 1e-5 \
  --val-data data/DPDD --val-dataset dpdd --val-split val \
  --val-max-images 4 --val-crop-size 128 --validate-every-steps 5 \
  --best-output outputs/checkpoints/nagi_sharpen_valaware_smoke.best.pt
```

The smoke run saved a best checkpoint and confirmed the selection logic works.
The 4-image validation subset is intentionally only a quick mechanism check; use a larger `--val-max-images` or `0` for model selection.

Validation-aware fine-tune:

- Started from `outputs/checkpoints/nagi_sharpen_stage5_dpdd_guard200.pt`.
- Ran 100 optimizer steps with LR `5e-6`, identity probability `0.35`, and gradient loss weight `0.04`.
- Validation selected the 25-step checkpoint as best: `outputs/checkpoints/nagi_sharpen_stage5_dpdd_valaware100.best.pt`.
- The packaged candidate `nagi_sharpen/checkpoints/nagi_sharpen_stage5_dpdd_guard.pt` now points to this selected checkpoint.

Visual-mode finding:

- A short SSIM/high-frequency/strong synthetic-defocus fine-tune did not improve validation PSNR or make the sample crops visibly better.
- The useful visible change currently comes from inference-side `detail_boost_*`, not from the neural checkpoint alone.
- `stage5-visual` is therefore kept separate from `stage5`: it is intended for preview/subjective correction, while `stage5` remains the metric-first safe candidate.

## Stage8 Synthetic Partial Defocus

Date: 2026-06-18

Goal:

- Improve without downloading new datasets or requiring user-side preparation.
- Train from existing DPDD sharp targets using stronger synthetic defocus.
- Mix Gaussian/disk blur and smooth partial defocus masks.

Implementation:

- Added `--synthetic-defocus-mode {gaussian,disk,mixed}`.
- Added `--synthetic-defocus-partial-prob`.
- Added `nagi_sharpen.tools.evaluate_synthetic_defocus` for fixed synthetic-defocus validation.

Training:

```bash
pixi run python -m nagi_sharpen.train data/DPDD outputs/checkpoints/nagi_sharpen_stage8_partial_synth300.pt \
  --dataset dpdd --split train \
  --resume nagi_sharpen/checkpoints/nagi_sharpen_stage5_dpdd_guard.pt \
  --epochs 1 --steps-per-epoch 600 --batch-size 2 --crop-size 256 --device mps \
  --identity-prob 0.08 \
  --synthetic-defocus-prob 1.0 \
  --synthetic-defocus-min-radius 1.6 \
  --synthetic-defocus-max-radius 5.5 \
  --synthetic-defocus-mode mixed \
  --synthetic-defocus-partial-prob 0.65 \
  --charbonnier \
  --gradient-loss-weight 0.10 \
  --laplacian-loss-weight 0.025 \
  --ssim-loss-weight 0.10 \
  --high-frequency-loss-weight 0.06 \
  --lr 1e-5
```

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage5 valaware100 best | synthetic partial defocus | 256 | 74 | -0.2544 dB | -0.0042 dB | 37 |
| stage8 partial synth300 | synthetic partial defocus | 256 | 74 | +0.3584 dB | +0.2740 dB | 61 |
| stage8 partial synth300 | reference + artifact-safe | 256 | 74 | +0.0455 dB | +0.0146 dB | 60 |
| stage9 multiscale384 best | synthetic partial defocus | 256 | 74 | +0.4602 dB | +0.3461 dB | 62 |
| stage9 multiscale384 best | reference + artifact-safe | 256 | 74 | +0.0567 dB | +0.0234 dB | 57 |

Finding:

- Stage8 clearly learns the synthetic partial-defocus restoration task.
- Stage8 transfers only weakly to the current real sample photos.
- This suggests the next meaningful improvement is not more short fine-tuning, but either a larger/multi-scale model or a more realistic synthetic defocus generator.

Stage9:

- Continued from stage8 with 384px crops and batch size 1.
- Validation selected the 50-step checkpoint as best.
- Synthetic partial-defocus PSNR improved further, from stage8's `+0.3584 dB` to `+0.4602 dB`.
- Real DPDD safe PSNR improved slightly over stage8, but still trails stage5.
- Sample contact sheets still do not show a dramatic subjective improvement, so the bottleneck is now domain transfer rather than the model's ability to solve the synthetic task.

Preview presets:

- `stage9-visual` packages the stage9 checkpoint with stronger local detail boost for clearer before/after viewing.
- `stage9-strong` is intentionally aggressive. It gives a more obvious subjective difference, especially on textured areas, but can emphasize edges and should be inspected at 100%.
- These presets are for preview/subjective correction, not metric-first evaluation.

## Stage10 Larger Model Trial

Date: 2026-06-18

Goal:

- Test whether a larger NAF-style tile model gives a clearer subjective defocus correction than Stage9.
- Keep the model practical for memory-bounded tile inference.

Architecture:

- Stage9: width 32, 2 blocks per level, 4 middle blocks, about 2.85M parameters.
- Stage10: width 48, 3 blocks per level, 6 middle blocks, about 9.15M parameters.

Training:

- Trained Stage10 from scratch for 300 optimizer steps on DPDD sharp targets with mixed synthetic full/partial defocus.
- Continued the best 300-step checkpoint for 200 additional steps with 384px crops.
- The 384px continuation was stopped early because M1/MPS training speed was too slow for quick iteration and validation was still weak.

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage9 multiscale384 best | synthetic partial defocus | 256 | 74 | +0.4602 dB | +0.3461 dB | 62 |
| stage10 big 300 final | synthetic partial defocus | 256 | 74 | -0.3172 dB | +0.0157 dB | 40 |
| stage10 big 300 best | synthetic partial defocus | 256 | 74 | -0.2403 dB | +0.0230 dB | 46 |
| stage10 big 1000 best, stopped at +200 | synthetic partial defocus | 256 | 74 | -0.1233 dB | +0.0454 dB | 51 |

Finding:

- Larger capacity alone did not beat Stage9 under the short synthetic-defocus curriculum.
- Stage10 was still improving, but the slope was too shallow for this to be the current preview/default checkpoint.
- Keep Stage9 as the active visual checkpoint for now.
- If Stage10 is resumed later, use a longer overnight run and select by synthetic-defocus validation, not DPDD real-pair PSNR alone.
- A checkpoint metadata bug was found during this trial: resumed models could be saved with stale CLI architecture settings. `save_checkpoint` now prefers the loaded model's own config to avoid width/block mismatches.

## Stage11 Realistic Synthetic Defocus

Date: 2026-06-18

Goal:

- Improve visible defocus correction without increasing model size.
- Make the synthetic defocus task closer to real partial/global defocus than the earlier Gaussian/disk blend.
- Select best checkpoints by fixed synthetic-defocus validation instead of only paired DPDD validation.

Implementation:

- Added `--synthetic-defocus-mode realistic`.
- The realistic generator blends small and large blur radii using smooth depth masks, low-frequency strength variation, optional channel-dependent blur, and mild noise.
- Added `--val-synthetic-defocus` so training can save best checkpoints by a deterministic synthetic-defocus validation set.

Training:

```bash
pixi run python -m nagi_sharpen.train data/DPDD outputs/checkpoints/nagi_sharpen_stage11_realistic_synth300.pt \
  --dataset dpdd --split train \
  --resume outputs/checkpoints/nagi_sharpen_stage9_multiscale384.best.pt \
  --epochs 1 --steps-per-epoch 300 --batch-size 1 --crop-size 256 --device mps \
  --identity-prob 0.06 \
  --synthetic-defocus-prob 1.0 \
  --synthetic-defocus-min-radius 1.4 \
  --synthetic-defocus-max-radius 6.2 \
  --synthetic-defocus-mode realistic \
  --synthetic-defocus-partial-prob 0.80 \
  --charbonnier \
  --gradient-loss-weight 0.10 \
  --laplacian-loss-weight 0.025 \
  --ssim-loss-weight 0.10 \
  --high-frequency-loss-weight 0.06 \
  --lr 8e-6 \
  --val-data data/DPDD --val-dataset dpdd --val-split val \
  --val-max-images 30 --val-crop-size 256 \
  --val-synthetic-defocus \
  --val-synthetic-defocus-radius 4.0 \
  --val-synthetic-defocus-mode realistic \
  --val-synthetic-defocus-partial-prob 0.80 \
  --val-synthetic-defocus-seed 11 \
  --validate-every-steps 100 \
  --best-output outputs/checkpoints/nagi_sharpen_stage11_realistic_synth300.best.pt
```

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage9 multiscale384 best | realistic synthetic defocus | 256 | 74 | +0.3653 dB | +0.3349 dB | 68 |
| stage11 realistic best | realistic synthetic defocus | 256 | 74 | +0.4881 dB | +0.4538 dB | 70 |
| stage9 multiscale384 best | mixed synthetic defocus | 256 | 74 | +0.4602 dB | +0.3461 dB | 62 |
| stage11 realistic best | mixed synthetic defocus | 256 | 74 | +0.6364 dB | +0.5036 dB | 65 |
| stage11 realistic best | reference + artifact-safe | 256 | 74 | +0.0565 dB | +0.0202 dB | 59 |

Finding:

- Stage11 beats Stage9 on the new realistic synthetic-defocus validation and also improves the older mixed synthetic validation.
- DPDD safe PSNR remains roughly comparable to Stage9, so the new training did not obviously damage conservative real-pair behavior.
- Stage11 is now packaged as `stage11-visual` and `stage11-strong`.

## Stage12 Realistic 384px Continuation

Date: 2026-06-18

Goal:

- Continue the Stage11 model with larger 384px crops while keeping the same compact architecture.
- Improve subjective fine-detail behavior without the slow Stage10 large-model path.

Training:

```bash
pixi run python -m nagi_sharpen.train data/DPDD outputs/checkpoints/nagi_sharpen_stage12_realistic384_synth700.pt \
  --dataset dpdd --split train \
  --resume outputs/checkpoints/nagi_sharpen_stage11_realistic_synth300.best.pt \
  --epochs 1 --steps-per-epoch 400 --batch-size 1 --crop-size 384 --device mps \
  --identity-prob 0.07 \
  --synthetic-defocus-prob 1.0 \
  --synthetic-defocus-min-radius 1.2 \
  --synthetic-defocus-max-radius 6.8 \
  --synthetic-defocus-mode realistic \
  --synthetic-defocus-partial-prob 0.82 \
  --charbonnier \
  --gradient-loss-weight 0.10 \
  --laplacian-loss-weight 0.025 \
  --ssim-loss-weight 0.10 \
  --high-frequency-loss-weight 0.065 \
  --lr 5e-6 \
  --val-data data/DPDD --val-dataset dpdd --val-split val \
  --val-max-images 30 --val-crop-size 256 \
  --val-synthetic-defocus \
  --val-synthetic-defocus-radius 4.0 \
  --val-synthetic-defocus-mode realistic \
  --val-synthetic-defocus-partial-prob 0.80 \
  --val-synthetic-defocus-seed 11 \
  --validate-every-steps 100 \
  --best-output outputs/checkpoints/nagi_sharpen_stage12_realistic384_synth700.best.pt
```

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage11 realistic best | realistic synthetic defocus | 256 | 74 | +0.4881 dB | +0.4538 dB | 70 |
| stage12 realistic384 best | realistic synthetic defocus | 256 | 74 | +0.5893 dB | +0.5674 dB | 71 |
| stage11 realistic best | mixed synthetic defocus | 256 | 74 | +0.6364 dB | +0.5036 dB | 65 |
| stage12 realistic384 best | mixed synthetic defocus | 256 | 74 | +0.7821 dB | +0.6061 dB | 67 |
| stage12 realistic384 best | reference + artifact-safe | 256 | 74 | +0.0556 dB | +0.0147 dB | 57 |

Finding:

- Stage12 improves both realistic and mixed synthetic-defocus validation over Stage11.
- DPDD safe behavior remains comparable to Stage11/Stage9.
- Stage12 is now the current visible candidate and is packaged as `stage12-visual` and `stage12-strong`.

## Stage13 Larger-Radius Defocus Tuning

Date: 2026-06-18

Goal:

- Nudge Stage12 toward larger-radius defocus, targeting severe flower-like blur cases.
- Keep the update conservative enough that texture/detail behavior does not regress.

Training:

- Continued from `outputs/checkpoints/nagi_sharpen_stage12_realistic384_synth700.best.pt`.
- Used 384px crops, lower LR `3e-6`, higher synthetic radius range `2.0-8.8`, and partial probability `0.86`.
- Planned 350 steps, stopped after 200 because validation gains had mostly flattened.

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage12 realistic384 best | large realistic synthetic defocus | 256 | 74 | +0.6953 dB | +0.5855 dB | 73 |
| stage13 largeblur384 best | large realistic synthetic defocus | 256 | 74 | +0.7132 dB | +0.5968 dB | 73 |
| stage12 realistic384 best | realistic synthetic defocus | 256 | 74 | +0.5893 dB | +0.5674 dB | 71 |
| stage13 largeblur384 best | realistic synthetic defocus | 256 | 74 | +0.6035 dB | +0.5755 dB | 71 |
| stage12 realistic384 best | mixed synthetic defocus | 256 | 74 | +0.7821 dB | +0.6061 dB | 67 |
| stage13 largeblur384 best | mixed synthetic defocus | 256 | 74 | +0.7971 dB | +0.6083 dB | 68 |
| stage13 largeblur384 best | reference + artifact-safe | 256 | 74 | +0.0562 dB | +0.0149 dB | 57 |

Finding:

- Stage13 gives a small but consistent gain over Stage12 on large-radius, standard realistic, and mixed synthetic validation.
- The improvement is not dramatic, but it does not regress DPDD safe behavior.
- Stage13 is now packaged as `stage13-visual` and `stage13-strong`.

## Stage13 Adaptive Inference

Date: 2026-06-18

Goal:

- Increase perceived correction locally on partially blurred areas without making the whole image uniformly aggressive.
- Use model residual activity as a local strength guide during inference.

Implementation:

- Added `adaptive_residual_*` inference settings.
- Added `detail_boost_residual_weight` so soft regions with model-predicted correction can receive detail boost even when original edge strength is low.
- Added `adaptive_blur_*` as a soft-boundary guide based on broad luminance transitions with weak fine edges.
- Added `stage13-adaptive` and `stage13-adaptive-strong` presets.

Results:

| Preset/settings | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage13 direct | realistic synthetic defocus | 256 | 74 | +0.6035 dB | +0.5755 dB | 71 |
| stage13 adaptive-safe | realistic synthetic defocus | 256 | 74 | +0.7559 dB | +0.6926 dB | 73 |
| stage13 adaptive-safe | reference + artifact-safe | 256 | 74 | -0.0093 dB | +0.0026 dB | 38 |
| stage13 adaptive-preview | realistic synthetic defocus | 256 | 74 | +0.7517 dB | +0.6921 dB | 69 |
| stage13 adaptive-preview | reference + artifact-safe | 256 | 74 | -0.2578 dB | -0.0584 dB | 30 |
| stage13 adaptive-safe + soft-boundary guide | realistic synthetic defocus | 256 | 74 | +0.7559 dB | +0.6926 dB | 73 |
| stage13 adaptive-safe + soft-boundary guide | reference + artifact-safe | 256 | 74 | -0.0093 dB | +0.0026 dB | 38 |
| stage13 adaptive-balanced | realistic synthetic defocus | 256 | 74 | +0.6858 dB | +0.6455 dB | 73 |
| stage13 adaptive-balanced | reference + artifact-safe | 256 | 74 | +0.0391 dB | +0.0268 dB | 43 |

Finding:

- Residual-guided adaptive inference improves the synthetic defocus task strongly.
- Strong adaptive/detail settings hurt DPDD real-pair PSNR, so they are preview-only.
- The soft-boundary guide did not materially change the current sample/eval results, but it is kept as a conservative hook for partial defocus boundaries.
- The packaged `stage13-adaptive` preset uses the balanced settings because they retain a positive DPDD validation delta while still improving synthetic defocus over direct Stage13.
- `stage13-adaptive-strong` is intentionally aggressive for subjective inspection.

Local tuning notes:

| Candidate | Count | Synthetic realistic delta | DPDD safe delta | Decision |
| --- | ---: | ---: | ---: | --- |
| A safe | 30 | +0.7321 dB | +0.0082 dB | Safe but less synthetic gain |
| B aggressive | 30 | +0.7905 dB | -0.0136 dB | Too risky for default |
| C balanced | 30 | +0.7638 dB | -0.0015 dB | Best 30-image tradeoff |
| C balanced | 74 | +0.6858 dB | +0.0391 dB | Packaged as `stage13-adaptive` |
| D metric-leaning | 30 | +0.7253 dB | +0.0119 dB | Good safety, weaker visual gain |
| E conservative | 30 | +0.6873 dB | +0.0188 dB | Too conservative |
| F middle | 30 | +0.7449 dB | +0.0063 dB | Did not beat C overall |

## Stage14 Sample Self-Supervision Trial

Date: 2026-06-18

Goal:

- Test whether the two local sample photos can adapt Stage13 to the user's image domain.
- Avoid requiring ground truth by selecting relatively detailed crops from the sample photos, synthesizing realistic defocus on them, and fine-tuning from Stage13.

Implementation:

- Added `ImageFolderDefocusDataset` and `--dataset sample-defocus`.
- The dataset samples several random crops and uses the highest-detail crop as the pseudo-sharp target before applying realistic synthetic defocus.
- This is intentionally experimental: if the source photo is already defocused, it can teach the model to preserve blur.

Training:

- Continued from `outputs/checkpoints/nagi_sharpen_stage13_largeblur384_synth1100.best.pt`.
- Used `../samples`, 384px crops, 120 steps, LR `2e-6`, radius range `1.4-7.5`, partial probability `0.90`, identity probability `0.12`, and 16 candidate crops.
- Validation during training used DPDD validation targets with fixed realistic synthetic defocus, radius `5.0`, partial probability `0.80`.

Results:

| Checkpoint | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage13 largeblur384 best | realistic synthetic defocus r5 p0.80 | 256 | 74 | +0.5248 dB | +0.5175 dB | 71 |
| stage14 sample selfsup final | realistic synthetic defocus r5 p0.80 | 256 | 74 | +0.4884 dB | +0.4602 dB | 71 |

Finding:

- The sample-domain self-supervised trial did not improve validation and should not replace Stage13.
- Visual contact sheets showed small texture hardening on `DSCF3093.JPG`, but no clear recovery on the severe flower defocus sample.
- Keep the `sample-defocus` path as an experiment hook, but do not package a Stage14 preset from this run.

## Stage13 Defocus-Map Inference

Date: 2026-06-18

Goal:

- Continue in the direction that can still improve perceived defocus correction without retraining.
- Add an explicit local map that raises correction on broad soft transitions with weak fine detail, while keeping flat areas and sharp edges safer.

Implementation:

- Added `defocus_map_*` inference settings.
- The map uses broad low-frequency contrast and suppresses areas with strong fine gradients.
- Added `stage13-defocus-map` and `stage13-defocus-map-strong` presets.

Results:

| Preset/settings | Eval mode | Crop | Count | Delta PSNR mean | Delta PSNR median | Improved |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| stage13 direct | realistic synthetic defocus r5 p0.80 | 256 | 74 | +0.5248 dB | +0.5175 dB | 71 |
| stage13-defocus-map safe | realistic synthetic defocus r5 p0.80 | 256 | 74 | +0.5564 dB | +0.5551 dB | 73 |
| stage13-defocus-map safe | DPDD paired safe | 256 | 74 | +0.0355 dB | +0.0247 dB | 43 |

Local tuning notes:

| Candidate | Count | Synthetic realistic r5 p0.80 delta | DPDD safe delta | Decision |
| --- | ---: | ---: | ---: | --- |
| Initial map | 30 | +0.6051 dB | -0.0274 dB | Too aggressive for default |
| Safe map | 30 | +0.5794 dB | -0.0060 dB | Good tradeoff |
| Safe map | 74 | +0.5564 dB | +0.0355 dB | Packaged as `stage13-defocus-map` |

Finding:

- The safe defocus-map preset slightly improves fixed synthetic defocus over Stage13 direct while keeping DPDD paired validation positive.
- Visual contact sheets show clearer texture tightening on `DSCF3093.JPG`.
- Severe flower defocus still does not truly reconstruct missing detail; the strong preset exposes the artifact limit and should remain preview-only.

## Stage13 Defocus-Map Local Contrast Trial

Date: 2026-06-18

Goal:

- Increase perceived focus on the areas selected by the defocus map without changing the model checkpoint.
- Keep the default preset safe, and use stronger settings only for visual/artifact-limit inspection.

Implementation:

- Added `local_contrast_*` inference settings.
- Added a public `defocus_activity_map()` helper and `inspect --write-defocus-map` for debugging the local guide.
- Applied local contrast only to `stage13-defocus-map-strong`; the normal `stage13-defocus-map` preset remains metric-safe.

Results:

| Candidate | Count | Synthetic realistic r5 p0.80 delta | DPDD safe delta | Decision |
| --- | ---: | ---: | ---: | --- |
| Safe map, no local contrast | 30 | +0.5794 dB | -0.0060 dB | Default candidate |
| Local contrast 0.04 | 30 | +0.5831 dB | -0.0066 dB | Too little gain for default |
| Local contrast 0.06 | 30 | +0.5863 dB | -0.0074 dB | Slightly less safe |
| Local contrast 0.10 | 30 | +0.5941 dB | -0.0093 dB | Strong preview only |

Finding:

- Local contrast improves synthetic metrics slightly and makes texture samples more visibly crisp.
- The gain is too small relative to the DPDD safety cost for the default preset.
- The strong preset now includes local contrast so it better represents the maximum useful subjective push before artifacts become obvious.

## Stage13 Soft-Edge Refine Trial

Date: 2026-06-18

Goal:

- Target the visible smeared boundary on severe flower-like defocus without pretending to reconstruct missing petal texture.
- Keep the normal `stage13-defocus-map` preset safe; expose edge tightening through the strong preset and CLI controls.

Implementation:

- Added `soft_edge_refine_*` inference settings.
- The mask uses broad blurred-edge activity plus optional defocus-map support, then applies a small-radius high-pass only on that edge band.
- Added the effect to `stage13-defocus-map-strong`; the normal preset remains unchanged.

Results:

| Candidate | Count | Synthetic realistic r5 p0.80 delta | DPDD safe delta | Decision |
| --- | ---: | ---: | ---: | --- |
| No edge refine | 30 | +0.5794 dB | -0.0060 dB | Keep as normal preset |
| Edge refine 0.04 | 30 | +0.5824 dB | -0.0083 dB | Too little visual gain for default |
| Edge refine 0.08 | 30 | +0.5862 dB | -0.0124 dB | Optional/preview only |
| Edge refine 0.18 | 30 | +0.5958 dB | -0.0266 dB | Strong flower-edge preview only |

Finding:

- Soft-edge refine can tighten flower/petal boundaries, but it hurts paired DPDD PSNR sooner than texture-oriented settings.
- It is useful as a subjective control for edge smear, not as the default production setting.
- Strong settings can produce dark outlines on severe flower samples, so inspect at 100%.
- Added `soft_edge_refine_halo_suppression` after the initial trial to reduce dark-side edge overshoot in the strong preview. It softens the black-outline failure mode but does not eliminate it on severe flower defocus.
- Replaced the strong preset's RGB soft-edge refine path with luma-only `soft_edge_tone_*`, `dark_halo_guard_*`, and `detail_boost_soft_edge_suppression`. This is more conservative around broad flower/petal boundaries while keeping texture gain on rock crops. The flower sample still shows that severe out-of-focus boundaries cannot be convincingly recovered by inference-time sharpening alone.

## Stage14 Halo-Aware Loss Prep

Date: 2026-06-19

Goal:

- Move the flower-edge problem from inference-time sharpening into training.
- Penalize black/dark artificial rims and over-strong gradients on broad defocus boundaries.

Implementation:

- Added `dark_halo_loss()`: luma-only one-sided penalty when prediction is darker than target on broad defocus edges.
- Added `soft_edge_consistency_loss()`: penalizes artificial luma gradients on broad blurred boundaries.
- Both losses use `soft_defocus_edge_mask()` from the blurred input and sharp target, and are optional via train CLI flags.
- Added `--dark-halo-loss-weight`, `--soft-edge-consistency-loss-weight`, and related margin/kernel controls.

Suggested short fine-tune:

```bash
pixi run python -m nagi_sharpen.train ../datasets \
  outputs/checkpoints/nagi_sharpen_stage14_halo_aware.pt \
  --dataset mixed --mix reloblur --mix rsblur --mix dpdd \
  --resume nagi_sharpen/checkpoints/nagi_sharpen_stage13_largeblur384.pt \
  --device mps --epochs 1 --steps-per-epoch 200 --batch-size 1 --crop-size 384 \
  --source-transfer srgb --synthetic-defocus-prob 0.55 \
  --synthetic-defocus-mode realistic --synthetic-defocus-min-radius 3 --synthetic-defocus-max-radius 7 \
  --synthetic-defocus-partial-prob 0.90 --identity-prob 0.08 \
  --charbonnier --gradient-loss-weight 0.08 --high-frequency-loss-weight 0.04 \
  --dark-halo-loss-weight 0.25 --dark-halo-loss-margin 0.008 \
  --soft-edge-consistency-loss-weight 0.12 --soft-edge-consistency-margin 0.012
```

Notes:

- This should not be expected to restore missing flower texture. The target is fewer artificial dark rims at similar visible sharpness.
- If the rock sample loses texture, lower `soft-edge-consistency-loss-weight` first.

Probe results:

| Candidate | Train steps | LR | Halo / edge weights | Synthetic realistic r5 p0.80 delta | Decision |
| --- | ---: | ---: | --- | ---: | --- |
| Stage13 baseline | 0 | - | - | +0.7006 dB | Keep |
| Stage14 halo-aware probe | 100 | 2e-4 | 0.25 / 0.12 | +0.6081 dB | Too much metric loss |
| Stage14 halo-aware probe light | 100 | 5e-5 | 0.08 / 0.035 | +0.6374 dB | Still below baseline |

Finding:

- The halo-aware losses are technically valid and smoke-tested, but quick ReLoBlur/RSBlur fine-tuning reduces synthetic defocus PSNR.
- Do not promote either probe checkpoint.
- The next useful experiment should either validate the loss on synthetic-only defocus first, or use much longer low-LR training with DPDD validation enabled before visual comparison.

## Stage14 DPDD Synthetic/Real Balance Probe

Date: 2026-06-27

Goal:

- Check whether the Stage14 losses failed because of the loss design itself or because the quick ReLoBlur/RSBlur mixed run moved the model away from synthetic defocus restoration.
- Use DPDD sharp targets for synthetic-only training, then add real DPDD blur back in to keep paired safety.

Training probes:

| Candidate | Data | Steps | LR | Synthetic prob | Halo / edge weights |
| --- | --- | ---: | ---: | ---: | --- |
| Stage14 synth control | DPDD train_c | 160 | 5e-5 | 1.00 | 0 / 0 |
| Stage14 synth halo | DPDD train_c | 160 | 5e-5 | 1.00 | 0.08 / 0.035 |
| Stage14 balanced | DPDD train_c | 200 | 3e-5 | 0.60 | 0.05 / 0.02 |

Evaluation settings:

- Validation: DPDD `val_c`, first 40 crops, 256px center crop.
- Synthetic: realistic defocus radius 5, partial probability 0.80.
- Inference: Stage13 safe defocus-map settings with soft-edge suppression/tone/guard enabled.

Results:

| Candidate | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Decision |
| --- | ---: | ---: | --- |
| Stage13 baseline | +0.6774 dB | +0.0318 dB | Current packaged baseline |
| Stage14 synth control | +0.9061 dB | -0.0813 dB | Synthetic gain, real paired regression |
| Stage14 synth halo | +0.8559 dB | -0.0257 dB | Halo loss reduces paired regression, but still negative |
| Stage14 balanced | +0.7775 dB | +0.0172 dB | Best current Stage14 probe; not enough to promote yet |

Finding:

- Synthetic-only fine-tuning works: the model can still move upward on defocus restoration when trained from DPDD targets.
- Halo-aware losses reduce the real-paired regression compared with synthetic-only control, but also reduce synthetic PSNR.
- The balanced probe is the first Stage14 run that improves synthetic defocus over Stage13 while keeping DPDD paired mean positive.
- Visual samples still do not show a decisive flower-edge recovery, so this should remain a candidate checkpoint rather than a packaged preset.
- Next step: run a longer balanced training with `--validate-every-steps` and save the best checkpoint by synthetic validation, then compare against paired validation before packaging.

## Stage14 Balanced Long Probe

Date: 2026-06-27

Goal:

- Continue the Stage14 balanced direction long enough to see whether the synthetic-defocus gain keeps improving.
- Save the best checkpoint by fixed synthetic validation instead of using the final training step.

Training:

- Resume: `nagi_sharpen/checkpoints/nagi_sharpen_stage13_largeblur384.pt`
- Output: `outputs/checkpoints/nagi_sharpen_stage14_balanced_long.pt`
- Best output: `outputs/checkpoints/nagi_sharpen_stage14_balanced_long.best.pt`
- Data: DPDD `train_c`, 600 steps, batch 1, crop 256.
- Mix: real DPDD 40%, synthetic realistic defocus 60%, identity 8%.
- LR: `3e-5`
- Loss: Charbonnier + gradient 0.08 + high-frequency 0.04 + dark halo 0.05 + soft-edge consistency 0.02.
- Validation during training: DPDD `val_c`, 40 crops, synthetic realistic radius 5, partial probability 0.80.

Training validation:

| Step | Synthetic validation delta | Decision |
| ---: | ---: | --- |
| 0 | +0.6377 dB | Initial Stage13 checkpoint through direct model validation |
| 100 | +0.6461 dB | Improved |
| 200 | +0.6813 dB | Improved |
| 300 | +0.6568 dB | Lower |
| 400 | +0.6675 dB | Lower |
| 500 | +0.7078 dB | Best |
| 600 | +0.5506 dB | Final step overfit/regressed |

Pipeline evaluation:

| Candidate | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Decision |
| --- | ---: | ---: | --- |
| Stage13 baseline | +0.6774 dB | +0.0318 dB | Packaged baseline |
| Stage14 balanced short | +0.7775 dB | +0.0172 dB | Safer candidate |
| Stage14 balanced long best | +0.8328 dB | +0.0034 dB | Stronger synthetic candidate, paired margin is thin |

Finding:

- Longer balanced training improved synthetic-defocus restoration beyond the short probe.
- The final 600-step checkpoint regressed; use the `*.best.pt` checkpoint from step 500, not the final output.
- DPDD paired remains barely positive on mean and positive on median, but the margin is much thinner than Stage13.
- Visual rock crops preserve/improve texture. Severe flower-edge crops still show only modest boundary tightening and can still show dark outline artifacts in strong preview mode.
- Do not package this as default yet. It is the current best Stage14 candidate for the next longer run or for an A/B visual review.

## Stage14 Guarded Validation Probe

Date: 2026-06-27

Goal:

- Avoid selecting checkpoints only because synthetic validation improves while paired DPDD regresses.
- Add a validation score that subtracts a penalty when paired validation falls below an acceptable delta.

Implementation:

- Added `validation_selection_score()`.
- Added train flags:
  - `--val-paired-guard-weight`
  - `--val-paired-guard-min-delta`
- When `--val-synthetic-defocus` is enabled and the guard weight is positive, training now also runs paired validation on the same validation pairs.
- Best checkpoint score becomes:
  - `synthetic_delta - guard_weight * max(guard_min_delta - paired_delta, 0)`

Guarded probe:

- Resume: Stage13.
- Data: DPDD train_c.
- Steps: 300.
- Synthetic probability: 0.60.
- LR/loss: same as Stage14 balanced long.
- Guard: `--val-paired-guard-weight 3.0 --val-paired-guard-min-delta 0.0`
- Best output: `outputs/checkpoints/nagi_sharpen_stage14_guarded_probe.best.pt`

Training validation:

| Step | Synthetic direct delta | Paired guard delta | Guarded score | Saved |
| ---: | ---: | ---: | ---: | --- |
| 0 | +0.6377 dB | +0.0516 dB | +0.6377 | Yes |
| 100 | +0.4716 dB | -0.1331 dB | +0.0721 | No |
| 200 | +0.6972 dB | -0.0035 dB | +0.6866 | Yes |
| 300 | +0.7154 dB | -0.0651 dB | +0.5201 | No |

Pipeline evaluation:

| Candidate | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Decision |
| --- | ---: | ---: | --- |
| Stage13 baseline | +0.6774 dB | +0.0318 dB | Packaged baseline |
| Stage14 balanced long best | +0.8328 dB | +0.0034 dB | Stronger synthetic, very thin paired margin |
| Stage14 guarded probe best | +0.7742 dB | -0.0154 dB | Guard works during direct validation, but pipeline paired still slightly negative |

Finding:

- The guard correctly rejected the 300-step checkpoint even though it had higher synthetic direct validation.
- Pipeline paired evaluation can still differ from direct validation, so the guard helps but is not sufficient by itself.
- Next useful change: either run pipeline-style paired validation for checkpoint selection, or package a separate model-selection tool that evaluates candidate checkpoints with the same tiled inference settings used for reports.

## Pipeline Checkpoint Selection Tool

Date: 2026-06-27

Goal:

- Select checkpoints with the same tiled inference path used by reports, rather than relying only on direct model validation inside training.
- Compare synthetic defocus and paired validation together, then rank candidates with a paired-regression penalty.

Implementation:

- Added `nagi_sharpen.tools.select_checkpoints`.
- Added console script `nagi-sharpen-select-checkpoints`.
- The tool runs:
  - fixed synthetic defocus pipeline evaluation
  - paired DPDD pipeline evaluation
  - score = `synthetic_delta - paired_guard_weight * max(paired_guard_min_delta - paired_delta, 0)`
- Default inference settings match the current Stage13 safe defocus-map evaluation path with soft-edge tone/guard controls enabled.

Smoke test:

```bash
pixi run python -m nagi_sharpen.tools.select_checkpoints data/DPDD \
  --weights nagi_sharpen/checkpoints/nagi_sharpen_stage13_largeblur384.pt \
  --max-images 1 --crop-size 64 --device cpu --tile-size 64 --overlap 16 --context 4
```

Stage14 candidate selection:

```bash
pixi run python -m nagi_sharpen.tools.select_checkpoints data/DPDD \
  --weights \
    nagi_sharpen/checkpoints/nagi_sharpen_stage13_largeblur384.pt \
    outputs/checkpoints/nagi_sharpen_stage14_balanced_long.best.pt \
    outputs/checkpoints/nagi_sharpen_stage14_guarded_probe.best.pt \
  --max-images 40 --crop-size 256 --device mps --tile-size 256 --overlap 64 --context 16 \
  --json reports/stage14_checkpoint_selection_eval40.json
```

Results:

| Candidate | Score | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Rank |
| --- | ---: | ---: | ---: | ---: |
| Stage14 balanced long best | +0.8328 | +0.8328 dB | +0.0034 dB | 1 |
| Stage14 guarded probe best | +0.7280 | +0.7742 dB | -0.0154 dB | 2 |
| Stage13 baseline | +0.6774 | +0.6774 dB | +0.0318 dB | 3 |

Finding:

- The separate selector reproduces the previous manual evaluations and makes candidate ranking repeatable.
- With default guard settings, Stage14 balanced long best is still selected because its paired delta remains slightly positive.
- Stage13 remains the safest paired checkpoint. Stage14 long best is the best defocus candidate but still not a default replacement without visual A/B approval.

## Stage14 Pipeline Step Selection

Date: 2026-06-27

Goal:

- Continue from Stage13 with a short balanced run, but save every 100 steps and select by the same tiled pipeline evaluation used for reports.
- Check whether a later step gives a clearer subjective correction without falling too far on paired DPDD validation.

Training:

- Resume: `nagi_sharpen/checkpoints/nagi_sharpen_stage13_largeblur384.pt`
- Output: `outputs/checkpoints/nagi_sharpen_stage14_pipeline_select.pt`
- Saved steps: 100, 200, 300, 400, 500. Intermediate step snapshots were removed
  during artifact cleanup; the selected step500 model is retained as
  `nagi_sharpen/checkpoints/nagi_sharpen_stage14_pipeline500.pt`.
- Data: DPDD `train_c`, 500 steps, batch 1, crop 256.
- Mix/loss: same balanced Stage14 recipe as the long probe.

Pipeline selection:

The historical selection compared Stage13 largeblur384 against Stage14 pipeline
steps 100, 200, 300, 400, and 500. The retained packaged candidate corresponds
to step500.

Results:

| Candidate | Score | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Improved paired crops |
| --- | ---: | ---: | ---: | ---: |
| Stage14 pipeline step500 | +0.8222 | +0.8757 dB | -0.0178 dB | 19 / 40 |
| Stage14 pipeline step400 | +0.7886 | +0.8882 dB | -0.0332 dB | 22 / 40 |
| Stage14 pipeline step200 | +0.6875 | +0.7355 dB | -0.0160 dB | 21 / 40 |
| Stage13 baseline | +0.6774 | +0.6774 dB | +0.0318 dB | 23 / 40 |
| Stage14 pipeline step100 | +0.5265 | +0.5265 dB | +0.0355 dB | 23 / 40 |
| Stage14 pipeline step300 | +0.4650 | +0.7572 dB | -0.0974 dB | 21 / 40 |

Final comparison against the previous best:

| Candidate | Score | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Decision |
| --- | ---: | ---: | ---: | --- |
| Stage14 balanced long best | +0.8328 | +0.8328 dB | +0.0034 dB | Package as `stage14-balanced` candidate |
| Stage14 pipeline step500 | +0.8222 | +0.8757 dB | -0.0178 dB | Package as `stage14-pipeline500` strong preview |
| Stage13 baseline | +0.6774 | +0.6774 dB | +0.0318 dB | Keep as safer baseline |

Finding:

- Step500 is the strongest synthetic-defocus restorer measured so far, but it gives a small negative paired DPDD mean.
- The previous Stage14 balanced long best remains the best overall candidate because it keeps paired validation slightly positive.
- Visual sheets were generated:
  - `reports/compare_DSCF3093_stage14_pipeline500.jpg`
  - `reports/compare_DSCF1731_stage14_pipeline500.jpg`
- The rock sample shows mild but visible tightening. The flower sample remains limited to boundary tightening; it still does not recover missing petal detail.
- Packaged checkpoints:
  - `nagi_sharpen/checkpoints/nagi_sharpen_stage14_balanced_long.pt`
  - `nagi_sharpen/checkpoints/nagi_sharpen_stage14_pipeline500.pt`

## Stage15 Guarded Low-LR Refinement

Date: 2026-06-27

Goal:

- Start from the packaged Stage14 balanced candidate and test whether a low-LR guarded continuation can keep the paired result safer while improving synthetic defocus.

Training:

- Resume: `nagi_sharpen/checkpoints/nagi_sharpen_stage14_balanced_long.pt`
- Output: `outputs/checkpoints/nagi_sharpen_stage15_guarded_refine.pt`
- Data: DPDD `train_c`, 300 steps, batch 1, crop 256.
- Mix: real DPDD 45%, synthetic realistic defocus 55%, identity 10%.
- LR: `1e-5`
- Loss: Charbonnier + gradient 0.08 + high-frequency 0.04 + dark halo 0.06 + soft-edge consistency 0.025.
- Direct validation guard: synthetic defocus plus paired guard, `paired_guard_weight=5.0`, `paired_guard_min_delta=0.02`.

Direct training validation:

| Step | Synthetic direct delta | Paired guard delta | Guarded score | Saved as best |
| ---: | ---: | ---: | ---: | --- |
| 0 | +0.7514 dB | +0.0110 dB | +0.7065 | Yes |
| 100 | +0.7779 dB | -0.0100 dB | +0.6281 | No |
| 200 | +0.7638 dB | -0.0078 dB | +0.6249 | No |
| 300 | +0.7628 dB | +0.0020 dB | +0.6726 | No |

Pipeline evaluation:

```bash
pixi run python -m nagi_sharpen.tools.select_checkpoints data/DPDD \
  --weights \
    nagi_sharpen/checkpoints/nagi_sharpen_stage14_balanced_long.pt \
    outputs/checkpoints/nagi_sharpen_stage15_guarded_refine.best.pt \
    outputs/checkpoints/nagi_sharpen_stage15_guarded_refine.pt \
  --max-images 40 --crop-size 256 --device mps --tile-size 256 --overlap 64 --context 16 \
  --json reports/stage15_guarded_refine_eval40.json
```

Results:

| Candidate | Score | Synthetic realistic r5 p0.80 delta | DPDD paired delta | Paired median | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage15 guarded refine final | +0.8450 | +0.8450 dB | +0.0231 dB | -0.0029 dB | Package as `stage15`, current best candidate |
| Stage14 balanced long | +0.8328 | +0.8328 dB | +0.0034 dB | +0.0348 dB | Keep as safer comparison |
| Stage15 guarded refine best | +0.8328 | +0.8328 dB | +0.0034 dB | +0.0348 dB | Same as initial Stage14 |

Finding:

- Direct validation did not select the final checkpoint, but pipeline validation did. This confirms that final selection should continue to use pipeline evaluation.
- Stage15 final improves synthetic defocus over Stage14 balanced long and raises paired mean to +0.0231 dB.
- The paired median is slightly negative and improved-crop count is 20/40, so Stage15 is a stronger candidate rather than a truly conservative default.
- Visual sheets:
  - `reports/compare_DSCF3093_stage15_guarded_refine.jpg`
  - `reports/compare_DSCF1731_stage15_guarded_refine.jpg`
- Packaged checkpoint:
  - `nagi_sharpen/checkpoints/nagi_sharpen_stage15_guarded_refine.pt`

## Stage15 Strong Visual Preset

Date: 2026-06-27

Goal:

- Keep the Stage15 model weights fixed and add a stronger visual preset for cases where the safe preset is too subtle.
- Increase subjective tightening mostly through defocus-map gated residual, detail boost, local contrast, and soft-edge tone, while keeping dark-halo guard active.

Implementation:

- Added `nagi_sharpen/configs/defocus_restoration_stage15_strong.json`.
- Added preset aliases:
  - `stage15-strong`
  - `stage15-visual-strong`

Finding:

- This is a viewing/production-tuning preset, not a separately trained checkpoint.
- It should be judged at 100% magnification because it intentionally trades some conservative behavior for clearer visual correction.

## Stage15 Petal Generate Probe

Date: 2026-06-27

Goal:

- Try a generative-leaning approach for the severe flower sample where faithful defocus restoration cannot recover missing petal detail.
- Add subtle procedural, vein-like texture only on bright pink defocused regions while keeping the model and tiled memory behavior unchanged.

Implementation:

- Added `apply_petal_texture_synthesis()` in tiled inference.
- Added `DeblurConfig` fields prefixed with `petal_texture_*`.
- The texture is deterministic from absolute tile coordinates, so the same large image should not get random per-tile seams.
- Added CLI pass-through flags for the petal texture controls.
- Added `apply_petal_edge_clarity()` to tighten soft petal boundaries before texture synthesis.
- Added petal controls to `nagi_sharpen.tools.contact_sheet` so safe/strong columns can use different petal generation amounts.
- Added a tile-origin stability test for the synthesized texture.
- Added experimental preset aliases:
  - `stage15-petal-generate`
  - `stage15-petal`

Visual result:

- `reports/compare_DSCF1731_stage15_petal_generate.jpg`
- `reports/compare_DSCF1731_stage15_petal_generate_v2.jpg`
- `reports/compare_DSCF1731_stage15_petal_generate_v3.jpg`
- `reports/compare_DSCF1731_stage15_petal_generate_v4.jpg`

Finding:

- The first version was too subtle.
- The v2 preset makes the synthesized petal texture visible and can make the flower feel less empty, but it is clearly a hallucinated texture rather than faithful reconstruction.
- The v3 preset adds petal-edge clarity before texture synthesis; it is the best current version for subjective flower improvement.
- The v4 contact sheet compares lower and higher petal generation amounts. Strong is visibly more synthetic, but also gives the clearest petal information.
- The periodic vein-line version was rejected because it produced obvious artificial line artifacts.
- The current petal preset replaced periodic lines with deterministic non-periodic tone noise; this removes the visible line artifact but makes the effect more subtle.
- Visual sheet after removing line artifacts:
  - `reports/compare_DSCF1731_stage15_petal_noline.jpg`
- Added `stage15-petal-natural` / `stage15-petal-edge` as a safer opt-in preset with no synthetic texture, focused on petal boundary clarity.
- Natural petal diagnostics:
  - `reports/diagnostic_DSCF1731_stage15_petal_natural.jpg`
  - `reports/compare_DSCF3093_stage15_petal_natural.jpg`
- This should remain opt-in and separate from `stage15` and `stage15-strong`.

Finding update:

- User feedback: `stage15-petal-natural` is only slightly better, but the improvement is visible.
- Rock sample side effect check did not show an obvious new failure.
- Keep `stage15-petal-natural` as the current safest flower-specific candidate.

Tooling update:

- Added the petal controls to `evaluate`, `evaluate_synthetic_defocus`, `inspect`, and `select_checkpoints`, not only to the CLI/contact sheet path.
- Smoke check passed with `select_checkpoints` on one 64px DPDD crop using `--petal-edge-clarity-amount`.
- `pixi run compile` and `pixi run test` pass after wiring these controls.

Vivid petal follow-up:

- Added `stage15-petal-vivid` / `stage15-petal-strong-natural` as a stronger opt-in flower-edge preset.
- Synthetic petal texture remains disabled; this candidate only increases guarded residual, local contrast, soft-edge tone, and petal-edge clarity.
- Visual sheets:
  - `reports/compare_DSCF1731_stage15_petal_vivid.jpg`
  - `reports/compare_DSCF3093_stage15_petal_vivid.jpg`
- Initial inspection: no visible periodic line artifact. The flower edges are slightly more present than `stage15-petal-natural`, while the rock sample becomes a little harder. Keep `stage15-petal-natural` as the safer candidate and use `stage15-petal-vivid` for stronger visual review.

## Stage16 Petal Generative Probe

Date: 2026-06-27

Goal:

- Move beyond the mostly-converged inference-time sharpening path.
- Add a more visible, generative-leaning flower/petal surface detail path while avoiding the previously rejected periodic line artifact.

Implementation:

- Added `apply_petal_detail_generation()`.
- Added `DeblurConfig` fields prefixed with `petal_detail_*`.
- The generated detail uses absolute-coordinate, non-periodic value noise, so the texture is stable across tile origins.
- Added `stage16-petal-generative` / `stage16-generative` preset aliases.
- Added CLI pass-through flags for `petal_detail_*`.
- Added contact-sheet controls for `--safe-petal-detail-amount`, `--strong-petal-detail-amount`, and shared detail shape controls.
- Added tests for HDR preservation, pink-region targeting, and tile-origin stability.

Visual result:

- `reports/compare_DSCF1731_stage16_petal_generative.jpg`
- `reports/compare_DSCF3093_stage16_petal_generative.jpg`
- `reports/compare_DSCF1731_stage16_petal_generative_obvious.jpg`

Finding:

- This is the first candidate that visibly changes the soft flower surface rather than only tightening edges.
- The result is intentionally not faithful reconstruction; it is plausible generated texture.
- The standard Stage16 preset is more usable. The `obvious` contact sheet is helpful for judging the upper artifact limit but is visibly synthetic at 100%.
- The rock sample does not appear to receive pink petal texture, but the stronger Stage16 base settings can still harden general texture. Keep it opt-in and flower-oriented.
- `pixi run compile` and `pixi run test` pass after this change.

Artifact rejection update:

- User feedback: the generated petal detail produced visible strange patterns.
- Reduced the default Stage16 petal detail to low-frequency luma-only support:
  - Lower `petal_detail_amount`
  - Lower `petal_detail_max_delta`
  - Larger `petal_detail_scale`
  - Disabled chroma generation
  - Removed fine/micro noise components from the default generation path
- New visual sheet:
  - `reports/compare_DSCF1731_stage16_petal_generative_softfix.jpg`
- The obvious/speckled settings should be treated as rejected and not used as a candidate.

## Natural Preset Stabilization

Date: 2026-06-27

Decision:

- Pause the generative direction and move the practical path back to natural correction.
- Treat `stage15` as the default general candidate.
- Treat `stage15-petal-natural` as the default flower/soft-edge candidate.
- Keep `stage15-strong` and `stage15-petal-vivid` for 100% visual review only.
- Keep `stage15-petal-generate` and `stage16-petal-generative` as experimental history only.

Implementation:

- Removed the short `stage16` alias so generated-detail experiments are not accidentally selected as a default.
- Updated README and CLI help to point users toward the Stage15 natural presets.
- Added `docs/NATURAL_PRESETS.md`.
- Added `nagi_sharpen.tools.preset_compare` for exact-preset crop comparison.
- Final natural comparison sheets:
  - `reports/final_DSCF3093_stage15_natural_compare.jpg`
  - `reports/final_DSCF1731_stage15_natural_compare.jpg`
