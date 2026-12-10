# How to reproduce the study

There are two levels. Level 1 needs only this repository and a few minutes.
Level 2 repeats all training runs and needs the datasets and several days of
computing on a laptop.

## Level 1. Rebuild the analyses and the figures from the released results

Requirements: Python 3.12 or later.

```bash
git clone https://github.com/sandeli-med/fracture-cdss.git
cd fracture-cdss
python -m venv .venv
# Windows:          .venv\Scripts\activate
# Linux or macOS:   source .venv/bin/activate
pip install -r requirements.txt

# 1. planned analyses of ANALYSIS_PLAN.md  ->  results/journal_summary.json
python scripts/journal_analysis.py --results results --fracatlas-csv PATH/TO/FracAtlas/dataset.csv

# 2. post hoc tables  ->  results/derived/
python analysis/derive_paper_numbers.py --results results --out results/derived

# 3. figures of the article  ->  paper/figures/
python analysis/make_figures.py --results results --derived results/derived --out paper/figures
```

Notes:

1. `scripts/journal_analysis.py` recomputes the primary metrics from the
   prediction tables and stops if they disagree with the files written by the
   pipeline. It uses 2,000 bootstrap resamples and the fixed seed 42.
2. `--fracatlas-csv` points to the `dataset.csv` of the FracAtlas release. It is
   needed only for the two subgroup analyses of the internal test partition
   (orthopaedic hardware, body region).
3. Steps 2 and 3 need only the packages in `requirements-analysis.txt`. The
   bootstrap in step 2 uses the fixed seed 20261209.

Where each number of the article comes from:

| Article | Source file |
|---|---|
| Table 1 | `results/fracatlas_efficientnet_b0/metrics/efficientnet_b0_training.json` (`class_balance`), `results/external_dataset.csv` |
| Table 2 | `results/fracatlas_efficientnet_b0/metrics/all_models.json`, Holm-adjusted p values in `results/journal_summary.json` |
| Table 3 | `results/derived/seeds_per_run.csv`, `seeds_aggregate.csv`, `external_strata_all_runs.csv` |
| Fig. 1 | training file (`data_audit`, `class_balance`) and external evaluation file of the primary run |
| Fig. 2 | `results/fracatlas_efficientnet_b0/predictions/all.csv`, `results/fracatlas_<network>/predictions/external_grazpedwri_predictions.csv` |
| Fig. 3 | `results/derived/seeds_per_run.csv` |
| Fig. 4 | `results/derived/calibration_curves.csv`, `results/derived/external_subgroups.csv` (copied from `results/journal_summary.json`) |
| Fig. 5 | `results/fracatlas_efficientnet_b0/figures/fig8_gradcam_examples.png` |
| Calibration, subgroups, false-positive rates, saliency agreement | `results/journal_summary.json` |
| Latency | `results/fracatlas_efficientnet_b0/metrics/inference_timing.json` |
| Every typeset value | `results/derived/manuscript_numbers.json` |

## Level 2. Repeat the whole study from the raw data

The run was made on Windows 11 with the launcher in `local_run/`. Its own
instructions are in `local_run/READ_ME_FIRST.txt`.

### 1. Get the data

Follow `docs/DATA.md`. Put the two downloads, as zip files or as unpacked
folders, into `local_run/data`.

### 2. Check, then run

```
local_run\1_CHECK.bat     installs the packages into local_run\venv, runs the tests,
                          rehearses the whole study on small synthetic images,
                          downloads the ImageNet weights, reads the two datasets,
                          measures the speed and writes a check report
local_run\2_RUN.bat       runs the study and writes everything into local_run\results
```

Both call `local_run/run_local.py` (`check` and `run`). A run that is stopped
can be started again with `2_RUN.bat`; finished stages are not repeated. On
another system, the stages can be started with `scripts/run_journal.py`.

### 3. What the run does, in order

| Stage | Duration on the study laptop |
|---|---|
| Check of the pretrained weights and of the FracAtlas copy | under 1 minute |
| Training of EfficientNet-B0, ResNet-50 and VGG16 with seed 42 | 2.3 h, 4.2 h and 17.1 h |
| Classical baselines, metrics, bootstrap intervals, paired tests | 6 minutes |
| External test of the three networks | 2 hours |
| Figures, latency, Grad-CAM on both cohorts | 5 hours |
| Four further training seeds of each network, with metrics and external test | 93 hours |
| Total | 123 hours |

Durations are in `results/JOURNAL_STATUS.json`.

### 4. Compare with the released results

Training on another processor or with other package versions will not give
bit-identical weights. Expect differences of the size reported between
training seeds in the article (standard deviation of the internal ROC-AUC
about 0.006 to 0.010, of the external ROC-AUC about 0.016 to 0.032). The data
partition does not depend on the hardware and should be identical: 2,818
training, 603 validation and 603 test images, with 503, 108 and 108 fractured.
