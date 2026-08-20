# Natural Presets

This project is currently prioritizing natural, low-artifact defocus cleanup.

## Recommended

Use `stage15` for general photos:

```bash
pixi run python -m nagi_sharpen deblur input.jpg output.jpg \
  --preset stage15 \
  --output-transfer srgb
```

Use `stage15-petal-natural` for flower or soft petal-edge photos:

```bash
pixi run python -m nagi_sharpen deblur input.jpg output.jpg \
  --preset stage15-petal-natural \
  --output-transfer srgb
```

For float32 Linear/HDR array input, use `DeblurPipeline.run_array()` and keep both transfer settings as `linear`.

## Review Only

- `stage15-strong`: stronger general preview.
- `stage15-petal-vivid`: stronger flower-edge preview.

Inspect these at 100%. They are useful for judging the visible limit, not as defaults.

## Experimental

- `stage15-petal-generate`
- `stage16-petal-generative`

These are retained for research history. Speckled/visible generated texture was rejected, so they should not be used as the natural path.

## Final Candidate Sheets

Use the exact-preset comparison helper to review `stage15` and `stage15-petal-natural` side by side:

```bash
pixi run python -m nagi_sharpen.tools.preset_compare samples/DSCF3093.JPG reports/final/final_DSCF3093_stage15_natural_compare.jpg \
  --device mps \
  --crop-size 512 \
  --max-crops 3 \
  --diagnostic
```

Current reference sheets:

- `reports/final/final_DSCF3093_stage15_natural_compare.jpg`
- `reports/final/final_DSCF1731_stage15_natural_compare.jpg`
