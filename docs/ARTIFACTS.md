# Artifact Layout

This project keeps generated artifacts out of the package code and retains only
the artifacts that still matter for inference or future refinement.

## Checkpoints

- `nagi_sharpen/checkpoints/`
  - Curated checkpoints used by packaged presets.
  - Keep these in place for inference, tests, and future fine-tuning.
- `outputs/checkpoints/`
  - Disposable training output area.
  - Safe to recreate on the next training run; no retained artifact depends on
    files living here anymore.

## Reports

- `reports/final/`
  - Final comparison sheets for the current recommended path.
- `reports/eval/`
  - Retained evaluation logs for the current Stage14 and Stage15 baselines.
- `reports/inspect/`
  - Larger inspection directories such as defocus-map dumps.

Only the final comparisons, selected evaluation summaries, and inspection
artifacts are retained.
