# Cleanup Candidates

This note records the lean layout after cleanup. The current inference path and
future fine-tuning both use the curated files in `nagi_sharpen/checkpoints/`.

## Keep

- `nagi_sharpen/checkpoints/`
  - Curated preset checkpoints.
  - Required for packaged presets and tests.
- `reports/final/`
  - Final comparison sheets for the current recommended natural path.
- `reports/README.md`
  - Explains the reports layout.

## Removed Items

The following classes of artifacts were removed because they were not required
for current inference or future refinement:

- `outputs/checkpoints/steps/`
  - Intermediate training snapshots.
- Stage10 and other exploratory `outputs/checkpoints` files
  - Experimental checkpoints that are superseded by curated packaged models.
- Flat compatibility symlinks in `reports/` and `outputs/checkpoints/`
  - Convenience links that only preserved older path shapes.
- Old `reports/compare/`, `reports/diagnostics/`, and `reports/contact/`
  - Visual experiment history that is no longer needed for the current path.
- Older `reports/eval/*`
  - Evaluation logs outside the retained Stage14 and Stage15 baselines.

## Red: Do Not Remove Casually

- `nagi_sharpen/checkpoints/nagi_sharpen_stage4.pt`
  - No duplicate was found under `outputs/checkpoints/`.
- `nagi_sharpen/checkpoints/*.pt`
  - Preset-facing artifacts.
- `data/`
  - Dataset cache and training data.

## Retained Reports

The retained report set is intentionally small:

- `reports/final/`
  - Current natural-path comparison sheets.
- `reports/inspect/`
  - Inspection dumps that can help diagnose the current samples later.
- Selected `reports/eval/`
  - Baseline evaluation summaries for the retained Stage14 and Stage15 path.
