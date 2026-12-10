# Results of the local run

This folder contains every file written by the run that produced the article.
Nothing was edited by hand. The run started on 29 November 2026 and finished on
4 December 2026 on one laptop (see `STATUS.json`). Code commit: `0b7ec9c`.

File paths stored inside the files are the Windows paths of the study machine
(for example `D:\fracture\data\...`). They identify an image by its file name.
They are not needed to use the files.

Convention used everywhere: label 1 = fracture, label 0 = no fracture;
`y_prob` = probability of fracture given by the model; an image is called
positive when `y_prob >= threshold`.

## 1. Files in this folder

| File | Content |
|---|---|
| `STATUS.json` | State of the finished run: code commit, data folders, seeds, wall-clock hours (123.4), Python and package versions (`pip_freeze`), processor, memory |
| `JOURNAL_STATUS.json` | One entry per stage of the run (54 stages) with its state, return code and duration in minutes, and a final summary entry; all stages ended with state `ok` |
| `WEIGHTS.json` | For each network: source of the ImageNet weights, download address, SHA-256 of the file, digest of the tensors |
| `fracatlas_copy_check.json` | Check that the FracAtlas copy on disk (4,085 files) is identical to the reference copy |
| `external_cache_record.json` | Record of the one-time conversion of the 20,327 GRAZPEDWRI-DX images to 224 x 224 inputs, with a verification of 200 images |
| `external_dataset.csv` | Copy of the metadata table of GRAZPEDWRI-DX (`dataset.csv`, CC BY 4.0, Nagy et al. 2022). One row per image: `filestem`, `patient_id`, `gender`, `age`, `laterality`, `projection`, `initial_exam`, `cast`, `metal`, `osteopenia`, `fracture_visible`, `diagnosis_uncertain`, `pixel_spacing`, `device_manufacturer`, ... An empty cell means that the finding is absent |
| `configs/` | The configuration file of each of the 15 runs. The files of the further seeds differ from the primary file only in the output folder; the training seed is passed on the command line and is stored in each training file as `train_seed` |
| `journal_summary.json` | Planned analyses of `ANALYSIS_PLAN.md`, written by `scripts/journal_analysis.py` from the files below: per-run metrics (`runs`), variability over seeds (`seeds`), paired comparisons with Holm-adjusted p values (`internal_comparisons`, `external_comparisons`), calibration with reliability bins (`calibration`), pre-specified subgroups (`subgroups`), false-positive rates with and without cast or metal (`external_shortcuts`), agreement of Grad-CAM maps with annotated boxes with intervals (`gradcam_localisation`), and 53 cross-checks against the files of the pipeline (`checks`, all passed). The internal subgroups (`subgroups.internal`: orthopaedic hardware, body region) and the counts in `fracatlas_release` come from the metadata table of FracAtlas, which was passed with `--fracatlas-csv` |
| `local/CHECK_REPORT.txt` | Report of the check made before the run: machine, test result, data folders, estimated duration |
| `local/data_probe.json` | Inventory of the two datasets as found on disk: file counts, columns and coding of the metadata tables |
| `local/pytest_report.txt` | Output of the test suite on the study machine: 237 collected, 235 passed, 2 skipped |
| `logs/local_console.txt`, `logs/journal_console.log` | Console output of the whole run, including every training epoch |

## 2. One folder per training run

`fracatlas_<network>` is the primary analysis (training seed 42).
`fracatlas_<network>_seed43` to `_seed46` are the further training seeds.
`<network>` is `efficientnet_b0`, `resnet50` or `vgg16`. All 15 runs use the same
data partition (split seed 42).

Each run folder contains:

| File | Content |
|---|---|
| `metrics/<network>_training.json` | Training record (section 3) |
| `metrics/<network>_eval.json` | Internal test metrics (section 4). For seed 42 of `resnet50` and `vgg16` these metrics are inside `fracatlas_efficientnet_b0/metrics/all_models.json` |
| `metrics/external_grazpedwri_eval.json` | External test metrics (section 5) |
| `metrics/all_models.json` | Internal metrics of the models evaluated together in that folder |
| `predictions/<network>.csv` | Validation and internal test predictions: `model`, `split` (`val` or `test`), `path`, `y_true`, `y_prob`; 603 rows per split |
| `predictions/external_grazpedwri_predictions.csv` | External predictions: `path`, `y_true`, `y_prob`; 20,327 rows |
| `logs/*.log` | Log of training, evaluation and external test of that run |

The folder `fracatlas_efficientnet_b0` holds, in addition, the files of the
primary analysis that concern all models:

| File | Content |
|---|---|
| `metrics/all_models.json` | Internal test metrics and bootstrap intervals of the five models, and the paired comparisons with EfficientNet-B0 (`comparisons`: DeLong test with `auc_a`, `auc_b`, `difference`, `z`, `p_value`; exact McNemar test with the two discordant counts `b01`, `b10` and `p_value`) |
| `metrics/LogisticRegression_eval.json`, `metrics/RandomForest_eval.json` | Internal metrics of the two classical baselines |
| `metrics/inference_timing.json` | Latency of one forward pass per network: `mean_ms`, `std_ms`, `median_ms`, `p95_ms`, 30 runs after 5 warm-up runs, 4 threads |
| `metrics/gradcam_cases.json` | The four example cases of the Grad-CAM figure with their probabilities |
| `predictions/all.csv` | Validation and test predictions of the five models in one table (6,030 rows) |
| `figures/` | Figures drawn by the pipeline itself, with `FIGURE_MANIFEST.md`. The article uses the figures in `paper/figures/`, drawn by `analysis/make_figures.py` from the same data; `fig8_gradcam_examples.png` is the source of Fig. 5 |
| `figures/audit_near_duplicate_pairs.png` | Contact sheet of the near-identical cross-partition pairs found by the audit |
| `efficientnet_b0_best.pt` | Not in this folder. The checkpoint is in `model/` |

## 3. Fields of `<network>_training.json`

| Field | Meaning |
|---|---|
| `architecture`, `train_seed`, `split_seed` | Network, seed of the training run, seed of the data partition |
| `best_val_auc`, `best_epoch`, `epochs_run` | Highest validation ROC-AUC, its epoch (counted from 0), number of epochs before early stopping |
| `train_seconds` | Training time in seconds |
| `history` | One entry per epoch: `epoch`, `train_loss` (class-weighted), `val_loss`, `val_auc` |
| `split_sizes`, `class_balance` | Number of images and of fractured images per partition |
| `split_level` | How the partition was made: at image level, stratified by label, copies of one picture kept together |
| `data_audit` | Audit of FracAtlas before the split: files found, rows of `dataset.csv`, the two images present in both class folders, the 59 excluded undecodable files with their error message, the rule and the groups of copies of one picture (`same_picture_groups`, `same_picture_group_members`), numbers included |
| `near_duplicate_audit` | Audit after the split: number of cross-partition pairs with a difference hash within 4 bits, and the list of the 111 pairs with a thumbnail correlation of 0.95 or more (`pairs_listed`: correlation, Hamming distance, partition, file and label of both images) |
| `pretrained_weights` | File and SHA-256 of the weights loaded before training |
| `config` | Complete configuration of the run |
| `environment` | Python, package versions, processor and memory at run time |
| `resumed_at_epochs` | Epochs at which an interrupted run was resumed (empty for all runs) |

## 4. Fields of `<network>_eval.json`

| Field | Meaning |
|---|---|
| `threshold_source` | Always `validation (youden)` |
| `test_metrics` | On the internal test partition at that threshold: `threshold`, `n`, `n_positive`, `accuracy`, `precision`, `recall_sensitivity`, `specificity`, `f1`, `confusion_matrix` (`tn`, `fp`, `fn`, `tp`), `roc_auc`, `pr_auc` (average precision), `prevalence` |
| `bootstrap_ci` | For each metric: `mean`, `ci_low`, `ci_high` of 2,000 class-stratified bootstrap resamples (95% percentile interval) |
| `high_sensitivity_operating_point` | Second threshold, the highest with a validation sensitivity of at least 0.95: threshold, validation sensitivity and specificity, test metrics and intervals |

## 5. Fields of `external_grazpedwri_eval.json`

| Field | Meaning |
|---|---|
| `threshold`, `threshold_source` | The threshold frozen from internal validation; it is not re-tuned |
| `n_images`, `n_patients`, `excluded_unreadable` | Size of the cohort; no image was excluded |
| `test_metrics` | Same metrics as in section 4, on the external cohort |
| `bootstrap_ci` | Intervals from 2,000 resamples of patients (`resampling_unit`: cluster, 6,091 groups) |
| `high_sensitivity_operating_point` | The second frozen threshold applied to the external cohort |
| `internal_roc_auc`, `delta_roc_auc_external_minus_internal` | Internal value and the difference external minus internal |

## 6. `gradcam/`

| File | Content |
|---|---|
| `<cohort>_efficientnet_b0_<case>_<i>.png` | Radiograph and Grad-CAM overlay of an example case. `<cohort>` is `internal` or `external`, `<case>` is `true_positive`, `true_negative`, `false_positive` or `false_negative`, four examples each |
| `<cohort>_efficientnet_b0_<case>_<i>_cam.npy` | The 224 x 224 Grad-CAM map of that case as a NumPy array |
| `<cohort>_efficientnet_b0_cases.json` | List of the example cases with label and probability |
| `<cohort>_<network>_localisation.csv` | One row per fractured image that has annotated fracture boxes: `stem`, `y_prob`, `predicted_positive`, `n_boxes`, `box_area` (share of the image covered by the boxes), `hit` (1 if the maximum of the map is inside a box), `distance_px` (distance from the maximum to the nearest box, 0 inside a box), `energy_in_box` (share of the map's mass inside the boxes), `max_x`, `max_y` (position of the maximum), `cam_empty` (1 if the map is zero everywhere) |
| `<cohort>_<network>_localisation_summary.json` | Summary of that table: `scored`, `hit_rate`, `hit_rate_within_15px_of_224`, `median_distance_px`, `mean_energy_in_box`, `mean_box_area`, `empty_maps` |

## 7. `derived/`

Written by `analysis/derive_paper_numbers.py` from the files above.

| File | Content |
|---|---|
| `seeds_per_run.csv` | One row per run (15 rows): threshold, internal and external metrics with intervals, training hours |
| `seeds_aggregate.csv` | Mean, standard deviation (n - 1), minimum and maximum over the five seeds of each network |
| `calibration.csv` | Brier score, calibration intercept, calibration slope and expected calibration error with 95% bootstrap intervals (the point estimates equal those in `journal_summary.json`; the intervals are an addition), for the three networks (seed 42) on the internal test partition and the external cohort |
| `calibration_curves.csv` | Points of the reliability diagrams (ten equal-width bins) |
| `near_duplicate_sensitivity.json` | Post hoc. Internal metrics after removing the 39 test images that have a near-identical counterpart in the training or validation partition |
| `external_subgroups.csv` | Pre-specified subgroups of the external cohort for the primary model (sex, age group, projection, cast, metal, osteopenia, initial examination), copied from `journal_summary.json` into a flat table |
| `external_strata_all_runs.csv` | Post hoc. External ROC-AUC of all 15 runs: pooled, without cast, with cast, initial examinations, follow-up examinations; mean probability by cast status |
| `external_operating_points.json` | Post hoc. External operating points of the primary model: frozen Youden threshold, frozen high-sensitivity threshold and, for description only, the threshold that is optimal on the external labels |
| `paper_numbers.json` | The derived numbers in one file |
| `manuscript_numbers.json` | Every value typeset in the article, keyed by a short name, as written when the manuscript was built |
