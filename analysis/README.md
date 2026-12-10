# Analysis scripts

Two scripts write the post hoc tables and the figures of the article from the
result files. The planned analyses are written by `scripts/journal_analysis.py`
(`results/journal_summary.json`); run it first. They need no image, no model and no GPU.

| Script | Reads | Writes | Time |
|---|---|---|---|
| `derive_paper_numbers.py` | `results/` (predictions, metrics, `external_dataset.csv`) | `results/derived/*.csv`, `*.json` | about 1 minute |
| `make_figures.py` | `results/` and `results/derived/` | `paper/figures/Fig1.pdf` to `Fig4.pdf`, `Fig5.png`, `FigS1.pdf` to `FigS3.pdf` | a few seconds |

```bash
pip install -r requirements-analysis.txt
python analysis/derive_paper_numbers.py --results results --out results/derived
python analysis/make_figures.py --results results --derived results/derived --out paper/figures
```

## `derive_paper_numbers.py`

| Function | What it computes |
|---|---|
| `seeds_tables` | Collects the metrics of the 15 runs and aggregates them over the five training seeds of each network |
| `calibration_tables` | Brier score, calibration intercept, calibration slope and expected calibration error with bootstrap intervals; points of the reliability diagrams |
| `near_duplicate_sensitivity` | Internal metrics after removing test images that the audit paired with a training or validation image |
| `external_subgroups` | Copies the pre-specified external subgroups of the primary model from `results/journal_summary.json` into a flat table |
| `external_strata_all_runs` | External ROC-AUC of all 15 runs, pooled and within cast and examination strata |
| `external_operating_points` | Sensitivity and specificity at the two frozen thresholds and at the threshold that is optimal on the external labels (description only) |

Statistical conventions:

- Internal test partition: 2,000 bootstrap resamples drawn within each class.
- External cohort (calibration intervals only): 1,000 resamples of patients. A patient drawn k times
  contributes all of his or her images with weight k.
- All intervals are 95% percentile intervals. All resampling uses the fixed
  seed `BOOT_SEED = 20261209`, so the output is the same at every run.
- Logistic models for the calibration intercept and slope are fitted without
  penalty by Newton's method (function `fit_logistic`).

## `make_figures.py`

One function per figure (`fig1_flow`, `fig2_roc`, `fig3_seeds`,
`fig4_calibration_subgroups`, `fig5_gradcam`, `figS1_training`, `figS2_pr`,
`figS3_reliability`). Every count and every curve is read from the result
files. The figures have no title inside the image, use sans-serif lettering of
8 to 10 points at a width of 174 mm, and distinguish every series by line style
or marker as well as by colour.

`fig5_gradcam` does not draw anything new. It takes the Grad-CAM panel written
by the pipeline (`results/fracatlas_efficientnet_b0/figures/fig8_gradcam_examples.png`)
and crops its heading line.
