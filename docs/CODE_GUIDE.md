# Code guide

Written by `docs/build_code_guide.py` from the source files. One section per file: its header
description as it stands in the file, then one line per function or class. An empty purpose
cell means that the function has no docstring; its name and the header of the file describe it.
The order follows the folders of the repository.

## src/

Library: data handling, models, training, evaluation, statistics, saliency.

### `src/__init__.py`

2 lines.

```text
Fracture detection CDSS - reproducible research pipeline.
```

### `src/baselines.py`

84 lines.

```text
Classical (non-deep) baselines.

Why these features
------------------
The audited manuscript specified "Logistic Regression on raw pixels" and
"Random Forest on hand-crafted texture features". Raw 224x224 pixels give
150,528 features for a few thousand samples - the model is then dominated by
regularisation, not signal, and the comparison is uninformative rather than
fair. We therefore use:

  * Logistic Regression on downsampled (32x32) intensity vectors + PCA.
  * Random Forest on Haralick-style texture descriptors (GLCM) plus intensity
    histogram and edge-density features.

Both are given the SAME train/val/test split and the SAME threshold-selection
protocol as the CNNs. Hyperparameters are FIXED (not tuned) for every model,
CNNs included; the paper states this. (An earlier docstring claimed tuning on
validation, which the code never did.)
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `load_gray(path: str, size: int=128)` |  |
| `pixel_features(path: str, size: int=32)` | Downsampled intensity vector for the logistic-regression baseline. |
| `texture_features(path: str)` | GLCM texture + intensity histogram + edge density. |
| `build_feature_matrix(paths, kind: str='texture')` |  |
| `logistic_regression_baseline(seed: int=42)` |  |
| `random_forest_baseline(seed: int=42)` |  |

### `src/collect_predictions.py`

109 lines.

```text
Merge every model's validation and test predictions into one file.

Why this module exists
----------------------
``scripts/run_all.sh`` evaluates all models from ``predictions/all.csv``, but
no code in the original repository wrote that file, and the two classical
baselines were never trained at all. The pipeline therefore stopped at the
evaluation stage, after hours of CNN training. This module closes that gap:

1. reads ``predictions/<arch>.csv`` written by ``src.train`` for each CNN;
2. trains logistic regression (pixels + PCA) and random forest (texture
   features) on the SAME training partition;
3. checks that every model was scored on exactly the same (split, path, label)
   rows, so paired DeLong and McNemar tests are valid;
4. writes ``<output_dir>/predictions/all.csv`` with columns
   model, split, path, y_true, y_prob.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `baseline_predictions(cfg, manifest: pd.DataFrame, root: Path)` |  |
| `check_alignment(df: pd.DataFrame)` | Every model must carry identical (split, path, y_true) rows. |
| `main()` |  |

### `src/config.py`

100 lines.

```text
Typed configuration loading with validation.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class DataConfig` |  |
| `class ModelConfig` |  |
| `class TrainConfig` |  |
| `class EvalConfig` |  |
| `class Config` |  |
| `Config.to_dict(self)` |  |
| `load_config(path: str \| Path)` | Load YAML into a validated Config. Unknown keys raise loudly. |

### `src/dataset.py`

656 lines.

```text
Dataset loading and leakage-safe splitting.

Split policy
------------
Splits are GROUPED by patient (or study) identifier when one is available.
A random image-level split on a dataset with multiple views per patient
inflates every metric, because near-duplicate views of the same limb land on
both sides of the split. This is the single most common reproducibility
failure in the fracture-detection literature.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `is_readable(path: str \| Path)` | Fully decode an image. ``Image.open`` alone only parses the header, so a truncated file passes it and then raises in the middle of an epoch. |
| `load_radiograph(path: str \| Path)` | Open a radiograph as 8-bit RGB, handling 16-bit and 32-bit sources. |
| `dhash(path: str \| Path, size: int=8)` | 64-bit difference hash of a grayscale thumbnail (near-duplicate key). |
| `_popcount64(x: np.ndarray)` | Number of set bits of every element of a uint64 array. |
| `_thumbnail(path: str \| Path, size: int=32)` | Standardised grayscale thumbnail, so that a dot product is a correlation. |
| `same_picture_groups(paths: list, max_hamming: int=4, min_corr: float=SAME_PICTURE_CORR)` | Groups of indices whose images are the same picture, or a near-identical exposure of the same limb, stored under different image ids. |
| `near_duplicate_audit(splits: dict[str, pd.DataFrame], root: Path \| None=None, max_hamming: int=4, max_listed...)` | Count, and list, image pairs that look alike across partitions. |
| `class RadiographDataset(Dataset)` | Binary radiograph classification dataset backed by a manifest DataFrame. |
| `RadiographDataset._resolve(self, rel: str)` |  |
| `RadiographDataset.labels(self)` |  |
| `RadiographDataset.class_balance(self)` |  |
| `_stratified_group_split(manifest: pd.DataFrame, val_fraction: float, test_fraction: float, seed: int, group_col...)` | Whole groups AND class balance, or None when the data are too few for it. |
| `grouped_split(manifest: pd.DataFrame, val_fraction: float, test_fraction: float, seed: int, group_col...)` | Split into train/val/test, grouping by patient where possible. |
| `verify_no_leakage(splits: dict[str, pd.DataFrame], group_column: str \| None='patient_id')` | Assert no group or file appears in more than one split. |
| `load_fracatlas_manifest(root: str \| Path, verify_images: bool=True)` | Build a manifest from an extracted FracAtlas release, and audit it. |
| `sniff_table(path: str \| Path)` | How a metadata table is written: text encoding, field separator, and the first line as it stands in the file. |
| `read_metadata_table(path: str \| Path)` | Read a metadata table whatever its encoding and separator (see ``sniff_table``); column names are returned without surrounding blanks, quotes or byte-order mark. Cell values are not changed. |
| `grazpedwri_columns(columns)` | The column that names the image file and the column that says whether a fracture is visible, by the rule used everywhere in this project (letter case is ignored). ``None`` where the table has no such column. |
| `load_grazpedwri_manifest(root: str \| Path, fracture_class_id: int=3)` | Build a binary manifest from GRAZPEDWRI-DX for EXTERNAL TESTING only. |

### `src/evaluate.py`

154 lines.

```text
Evaluation driver: metrics, bootstrap CIs, paired significance tests, timing.

Threshold discipline
--------------------
`select_threshold` runs on VALIDATION probabilities. The chosen value is then
frozen and applied to test. Every reported test metric therefore uses an
operating point that never saw the test labels.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `measure_inference_time(model, device, image_size: int=224, n_warmup: int=5, n_runs: int=30)` | Single-image latency. Warm-up runs are discarded (first passes allocate). |
| `evaluate_model(name: str, y_val, p_val, y_test, p_test, cfg, out_dir: Path, logger=None)` | Full evaluation of one model with validation-selected threshold. |
| `compare_models(y_test, prob_map: dict[str, np.ndarray], thr_map: dict[str, float], reference: str)` | Paired DeLong (AUC) and McNemar (decisions) against a reference model. |
| `main()` |  |

### `src/explainability.py`

137 lines.

```text
Grad-CAM (Selvaraju et al., ICCV 2017, doi:10.1109/ICCV.2017.74).

Implementation notes
--------------------
* Hooks capture activations on forward and gradients on backward from the
  last convolutional feature map.
* For a single-logit binary head, the scalar backpropagated is the logit
  itself. Backpropagating the sigmoid probability instead would attenuate
  gradients wherever the model is confident (sigmoid saturation), producing
  misleadingly flat maps.
* Grad-CAM is an explanation of the MODEL, not a fracture localiser. Overlap
  with a radiologist's annotation is a plausibility check, never evidence of
  clinical correctness.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `disable_inplace_activations(model: torch.nn.Module)` | Set inplace=False on every activation. Required for backward hooks. |
| `class GradCAM` | Gradient-weighted Class Activation Mapping for a single-logit model. |
| `GradCAM._save_activation(self, module, inp, out)` |  |
| `GradCAM._save_gradient(self, module, grad_in, grad_out)` |  |
| `GradCAM.close(self)` |  |
| `overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float=0.4)` | Blend a jet-coloured CAM over a grayscale/RGB image in [0,1]. |
| `select_representative_cases(y_true, y_prob, threshold: float)` | Pick the most confident TP/TN and the worst FP/FN for the figure panel. |

### `src/external_test.py`

155 lines.

```text
External testing on an independent cohort (CLAIM item 33).

Protocol
--------
The trained model AND the operating threshold are both frozen before the
external cohort is touched. Nothing from the external set influences training,
tuning, or threshold selection. Re-tuning the threshold on external data would
convert an external test into a second internal test and destroy the estimate
this script exists to produce.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class TolerantDataset(Dataset)` | Record an undecodable image instead of aborting the whole cohort. |
| `main()` |  |

### `src/figures.py`

222 lines.

```text
Publication figure generation from real experimental outputs.

Every function here consumes arrays produced by an actual run. None of them
synthesises data. Figures that are conceptual (e.g. system architecture) are
generated by a separate script and are explicitly captioned as conceptual.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `fig_training_curves(history: list[dict], out: Path, title_suffix: str='')` |  |
| `fig_confusion(y_true, y_pred, out: Path, labels=('No fracture', 'Fracture'))` |  |
| `fig_roc(y_true, prob_map: dict[str, np.ndarray], out: Path)` |  |
| `fig_pr(y_true, prob_map: dict[str, np.ndarray], out: Path)` |  |
| `fig_model_comparison(results: dict, out: Path, metric: str='roc_auc')` | Bar chart WITH bootstrap CI error bars. Bars without CIs are not publishable. |
| `fig_dataset_distribution(splits: dict[str, dict], out: Path)` |  |
| `fig_gradcam_panel(cases: dict, out: Path)` | cases: {label: {'image':HxWx3, 'cam':HxW, 'prob':float, 'truth':int}} |
| `fig_near_duplicate_pairs(pairs: list[dict], root: Path \| None, out: Path, max_pairs: int=24, thumb: int=160)` | Contact sheet of the closest cross-partition pairs, for inspection by eye. |
| `fig_inference_time(timings: dict[str, dict], out: Path)` |  |
| `fig_patient_flow(counts: dict, out: Path)` | CLAIM item 35: flow of images from release to analysis. |

### `src/models.py`

175 lines.

```text
Model definitions.

Design notes
------------
* All CNNs share one classification head so the comparison is architecture-
  driven, not head-driven. Weakening a baseline by giving it a different head
  would invalidate the benchmark.
* `pretrained=False` is supported and reported honestly: ImageNet
  initialisation is a substantive experimental variable, not a detail.
* Grayscale radiographs are replicated to 3 channels because ImageNet stems
  expect 3. The alternative (averaging the stem kernel) is also implemented
  for the `in_channels=1` path.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class ClassifierHead(nn.Module)` | GAP -> Dense(hidden, ReLU) -> Dropout -> 1 logit. |
| `ClassifierHead.forward(self, x: torch.Tensor)` |  |
| `class SmallCNN(nn.Module)` | Compact from-scratch CNN. |
| `SmallCNN.forward(self, x)` |  |
| `build_model(architecture: str='efficientnet_b0', pretrained: bool=True, dropout: float=0.5, head_hi...)` | Construct a binary classifier with a shared head. |
| `_load_local_weights(net: nn.Module, path: str \| None)` | Load a full torchvision state dict; refuse anything incomplete. |
| `_adapt_first_conv_to_grayscale(net: nn.Module)` | Average pretrained RGB stem kernels into a single-channel stem. |
| `get_target_layer(net: nn.Module, architecture: str)` | Last conv feature map used by Grad-CAM. |
| `count_parameters(net: nn.Module)` |  |
| `set_backbone_trainable(net: nn.Module, trainable: bool)` | Freeze/unfreeze everything except the ClassifierHead (staged fine-tuning). |

### `src/preprocessing.py`

67 lines.

```text
Image preprocessing and augmentation.

Scientific note on normalisation
--------------------------------
The audited manuscript specified z-score normalisation while also using
ImageNet-pretrained weights. Those are incompatible: ImageNet backbones expect
inputs normalised with ImageNet channel statistics. Feeding per-image z-scores
to an ImageNet stem shifts the input distribution away from what the pretrained
filters expect and degrades transfer.

We therefore expose both and default to ImageNet statistics whenever
`pretrained=True`. `per_image_zscore` remains available for from-scratch
training, where it is the better choice for radiographs (it normalises out
exposure/contrast differences between machines).
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class PerImageZScore` | x' = (x - mu) / sigma computed per image. Robust to exposure drift. |
| `build_transforms(image_size: int=224, train: bool=False, normalisation: str='imagenet')` | Build a deterministic (eval) or augmented (train) transform pipeline. |

### `src/statistics.py`

274 lines.

```text
Metrics and inferential statistics.

Methodology
-----------
* Point estimates alone are not reportable. Every headline metric is
  accompanied by a percentile bootstrap CI (default 2000 resamples, 95%).
* Operating threshold is chosen on the VALIDATION set and then applied,
  frozen, to test. Selecting it on test inflates sensitivity/specificity.
* DeLong's test is used for paired AUC comparison (correlated ROC curves on
  the same test set). A naive two-sample t-test on AUCs is invalid here
  because the models are evaluated on identical cases.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `select_threshold(y_true: np.ndarray, y_prob: np.ndarray, strategy: str='youden', fixed: float=0.5)` | Pick an operating point. MUST be called on validation data only. |
| `select_threshold_at_sensitivity(y_true: np.ndarray, y_prob: np.ndarray, target: float=0.95)` | Highest threshold whose sensitivity reaches ``target``. VALIDATION only. |
| `compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float)` | Full metric panel at a fixed threshold. |
| `bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, n_boot: int=2000, ci: float=0...)` | Percentile bootstrap CIs; cluster bootstrap when ``groups`` is given. |
| `_summarise(acc: dict, n_boot: int, ci: float)` |  |
| `_cluster_bootstrap_ci(y_true, y_prob, threshold, n_boot, ci, seed, groups)` |  |
| `_stratified_bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, n_boot: int=2000, ci: float=0...)` | Stratified percentile bootstrap CIs for every scalar metric. |
| `_midrank(x: np.ndarray)` |  |
| `delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray)` | Two-sided DeLong test for two correlated ROC AUCs. |
| `mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray)` | Exact McNemar test on paired binary predictions. |

### `src/train.py`

361 lines.

```text
Training driver.

Protocol
--------
Staged transfer learning, matching the corrected methodology:
  Stage 1 - backbone frozen, train the head only (`head_only_epochs`).
  Stage 2 - unfreeze everything, continue at the same LR.
Checkpoint selection is on validation ROC-AUC, never on test.

Class imbalance is handled with `pos_weight` in BCEWithLogitsLoss rather than
resampling, so that the validation distribution stays at the true prevalence
and threshold selection is not distorted.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `describe_split(cfg: Config, manifest: pd.DataFrame, data_audit: dict \| None)` | What the partition guarantees, in words, for the results record. |
| `make_loaders(cfg: Config, manifest: pd.DataFrame, root: Path, logger, loader_seed: int \| None=None)` |  |
| `predict(model, loader, device)` |  |
| `save_atomic(obj: dict, path: Path, attempts: int=20)` | Write a checkpoint so that an interruption leaves the previous file or the new one, never half a file: the bytes go to a temporary name, are flushed to disk, and the name is switched in one step. On Windows another program (an antivirus scan of the file just written) can hold the target for a moment, so the switch is retried. |
| `load_resume_state(last: Path, device, logger)` | The saved state of an interrupted run, or None when the file cannot be read (power cut while it was written). An unreadable file is set aside and the run starts again from the first epoch; with the same seeds that gives the result of an uninterrupted run. |
| `train(cfg: Config, manifest: pd.DataFrame, root: Path, out_dir: Path, arch: str \| None=None, ...)` | Train one model. With ``resume`` the run continues from the last completed epoch saved in ``<arch>_last.pt`` (RNG states included), so a machine restart costs at most one epoch. ``stop_after_epochs`` ends this call after that many epochs of THIS call (used by the tests and by runs that must fit in a time slot); the next call with ``resume`` continues. |
| `main()` |  |

### `src/utils.py`

155 lines.

```text
Reproducibility, logging, and environment-capture utilities.

Scientific rationale
--------------------
Every number this project reports must be traceable to (a) a fixed random
seed, (b) a recorded software/hardware environment, and (c) a config file.
`capture_environment()` is written into every results directory so a reader
can tell exactly what produced a metric.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `set_global_seed(seed: int, deterministic: bool=True)` | Seed every RNG the pipeline touches. |
| `seed_worker(worker_id: int)` | DataLoader worker seeding (workers otherwise re-randomise). |
| `get_logger(name: str, log_file: Path \| None=None)` |  |
| `_version(module: str)` |  |
| `_git_hash()` |  |
| `describe_cpu()` | CPU model name. ``platform.processor()`` returns only "x86_64" on Linux, which says nothing about the machine a latency was measured on. |
| `capture_environment()` | Snapshot everything needed to reproduce a run. |
| `save_json(obj: Any, path: Path)` |  |
| `class Timer` | Context manager for wall-clock timing. |

## scripts/

Command-line scripts: the run, the planned analyses, figures, checks.

### `scripts/cache_external.py`

248 lines.

```text
Decode an external cohort once and store the model input images.

The external cohort holds 20,327 large 16-bit PNG files. Decoding them again
for every model and every training seed would take most of the session, so
the deterministic part of the evaluation transform is applied once:

    load_radiograph (16-bit to 8-bit, as in src/dataset.py)
    -> torchvision Resize((S, S)), the first step of build_transforms(train=False)
    -> saved as an 8-bit greyscale PNG (lossless)

Reading a cached file through the unchanged loader gives the same tensor as
reading the original: an 8-bit greyscale PNG becomes the same RGB image, and
Resize to the size the image already has copies it. The equality is tested in
tests/test_external_cache.py and re-checked here on a sample (--verify).

Usage
-----
    python scripts/cache_external.py --src-root data/GRAZPEDWRI-DX         --out cache/GRAZPEDWRI-DX_224 --image-size 224 --workers 4
Writes <out>/images/<stem>.png, <out>/dataset.csv (copied) and
<out>/CACHE_RECORD.json. Undecodable files are listed, not cached: the
external test then reports them as missing instead of scoring a blank image.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `_sha256(path: Path)` |  |
| `find_images_with_report(src_root: Path)` | Every PNG below the root, by stem, and what was done about stems found more than once. Some redistributions hold the pictures twice (the release folders ``images_part1..4`` and a second tree prepared for a detector). |
| `find_images(src_root: Path)` | Every PNG below the root, by stem (see find_images_with_report). |
| `replace_when_free(tmp: str, dst: str, attempts: int=20)` | Switch a finished file to its final name. On Windows another program can hold the target for a moment (antivirus scan), so the switch is retried. |
| `resize_like_pipeline(img: Image.Image, size: int)` |  |
| `_one(job: tuple[str, str, str])` |  |
| `_init(size: int)` |  |
| `verify_sample(src: dict[str, Path], out_images: Path, size: int, n: int, seed: int=0)` | Tensor from the original file versus tensor from the cached file. |
| `main()` |  |

### `scripts/delong_null_calibration.py`

17 lines.

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `load(c, name)` |  |

### `scripts/download_data.py`

305 lines.

```text
Download and lay out the two public datasets, with checksums.

    python scripts/download_data.py --dataset fracatlas  --out data
    python scripts/download_data.py --dataset grazpedwri --out data
    python scripts/download_data.py --dataset both       --out data

What it does
------------
1. Asks the figshare API which files belong to the article, so no file id is
   hard-coded (ids change when a dataset is re-versioned).
2. Downloads each file with resume, and compares its MD5 with the one figshare
   publishes. A mismatch aborts: a silently corrupted archive would otherwise
   surface hours later as an unreadable image.
3. Extracts and arranges the layout the loaders expect:
       <out>/FracAtlas/images/{Fractured,Non_fractured}/*.jpg, dataset.csv
       <out>/GRAZPEDWRI-DX/images/*.png, dataset.csv
4. Writes <out>/<name>/DOWNLOAD_RECORD.json (files, sizes, MD5, date, counts).

Both datasets are CC BY 4.0 and need no login.
FracAtlas      doi:10.6084/m9.figshare.22363012   (about 0.3 GB)
GRAZPEDWRI-DX  doi:10.6084/m9.figshare.14825193   (about 15 GB, 16-bit PNG)
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `_open(url: str, headers: dict \| None=None, timeout: int=60)` |  |
| `list_files(article_id: int, api: str=API)` | Files of a figshare article: name, size, download_url, md5. |
| `md5sum(path: Path, chunk: int=1 << 22)` |  |
| `download(url: str, dest: Path, size: int \| None=None, retries: int=5)` | Resumable download. Leaves a .part file behind if interrupted. |
| `resolve_files(name: str, api: str=API)` |  |
| `fetch_file(f: dict, raw: Path)` | Download one file and check its MD5 against the one figshare publishes. |
| `fetch_article(name: str, raw: Path, api: str=API)` |  |
| `extract_all(raw: Path, work: Path)` |  |
| `prepare_fracatlas(out: Path, api: str=API, keep_archives: bool=False)` |  |
| `prepare_grazpedwri(out: Path, api: str=API, keep_archives: bool=False)` |  |
| `main()` |  |

### `scripts/estimate_runtime.py`

236 lines.

```text
Profile this machine and estimate how long the full experiment will take.

Runs a short, real training benchmark (forward pass, loss, backward pass,
optimiser step) at the configured batch size and image size, then extrapolates
to the full schedule. The numbers come from measurement on your hardware, not
from a table of typical values.

Usage
-----
    python scripts/estimate_runtime.py
    python scripts/estimate_runtime.py --dataset-size 4083 --steps 8
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `human(seconds: float)` |  |
| `describe_machine()` |  |
| `benchmark(arch: str, device: torch.device, batch: int, size: int, steps: int)` | Seconds per training step, measured. Warm-up steps are discarded. |
| `main()` |  |

### `scripts/fill_placeholders.py`

788 lines.

```text
Fill the manuscript from executed results. Nothing is typed by hand.

Why this exists
---------------
Transcribing results is the step where a 0.847 becomes a 0.85 and where a
number the author remembers replaces the number the pipeline produced. Every
value here is read from a JSON file written by the pipeline, formatted and
substituted. The sentences that only RESTATE numbers (which differences are
significant, how far the external result moved, what was excluded) are
generated by fixed rules from the same files, so their wording cannot drift
away from the tables.

It refuses to invent anything. A placeholder whose source is missing is left
in place and reported. Five placeholders need a human and are read from
``manual_notes.json``: R27 and R31note (what two figures SHOW), AFFIL, EMAIL,
URL.

Usage
-----
    python scripts/fill_placeholders.py --docx paper/template.tex \
        --results results/fracatlas_efficientnet_b0 --out paper/paper_filled.tex
    python scripts/fill_placeholders.py ... --notes paper/manual_notes.json
    python scripts/fill_placeholders.py ... --dry-run
    python scripts/fill_placeholders.py --check paper/paper_filled.tex
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class Raw(str)` | A value that already is LaTeX (a generated sentence): not escaped again. |
| `f3(x: Any)` |  |
| `f4(x: Any)` |  |
| `pct(x: Any)` |  |
| `ci(block: dict, key: str)` | Render a bootstrap interval as '0.812 to 0.897'. |
| `integer(x: Any)` |  |
| `p_value(x: Any)` |  |
| `signed(x: Any)` |  |
| `tex_signed(x: Any)` | Signed number with a true minus sign (a text-mode '-' is a hyphen). |
| `tex_escape(s: str)` |  |
| `tex_int(n: int)` |  |
| `tex_ci(block: dict, key: str)` |  |
| `num_word(n: int)` | Numbers below ten as words, as IEEE style asks in running text. |
| `plural(n: int, one: str, many: str \| None=None)` |  |
| `join_names(items: list[str])` |  |
| `clean_cpu(name: str)` | 'Intel(R) Xeon(R) CPU @ 2.20GHz' -> 'Intel Xeon CPU @ 2.20GHz'. |
| `load(path: Path)` |  |
| `holm(pvals: dict[str, float])` | Holm step-down adjusted p-values. |
| `sentence_exclusions(audit: dict \| None)` | X1: what the release contained and what was excluded (measured). |
| `sentence_significance(allm: dict)` | R25note: DeLong differences that survive Holm correction, with direction. |
| `rank_phrase(allm: dict)` |  |
| `sentence_d1(ev: dict, allm: dict)` |  |
| `sentence_d2(ev: dict, ext: dict)` |  |
| `sentence_d3(ev: dict, ext: dict)` |  |
| `sentence_d4(ev: dict, ext: dict)` |  |
| `sentence_d5(ev: dict, ext: dict)` |  |
| `sentence_seeds(ms: dict \| None)` |  |
| `sentence_copies(fr: dict \| None, sens: dict \| None)` | X2: the full-resolution check of the listed pairs, and its effect on the test. |
| `sentence_hardware(hw: dict \| None)` | X3: implants as a proxy for the positive label, and the test without them. |
| `build_map(res: Path, notes_path: Path \| None=None)` | Map every placeholder id to a formatted value. Missing sources are noted. |
| `mutation_macros(record: dict)` | LaTeX macro block from a mutation-testing record, plus any problems. |
| `latest_mutation_record(explicit: str \| None)` |  |
| `apply_mutation_macros(text: str, record_path: Path \| None)` |  |
| `fill_tex(tex_path: Path, values: dict[str, str], out: Path \| None, dry_run: bool, mutation: Path...)` | LaTeX mode: replace \FILL{id} with the value, escaped for TeX. |
| `detex(s: str)` |  |
| `fill(docx_path: Path, values: dict[str, str], out: Path \| None, dry_run: bool)` |  |
| `check(tex_path: Path)` | Exit status 1 if the file still holds a placeholder. Use before upload. |
| `main()` |  |

### `scripts/finalize_manuscript.py`

158 lines.

```text
Produce the submission copy of the manuscript.

Removes the working scaffolding and applies the terminology the CLAIM 2024
Update requires, then refuses to write the file if anything unresolved remains.

What it strips
--------------
* AUTHOR NOTE boxes (blue)
* REMOVED boxes (red)
* Appendix A (fill-in guide) and Appendix B (change log)

What it renames
---------------
* "external validation" -> "external testing", per the 2024 Update, which
  discourages "validation" as ambiguous. The word is left alone where it names
  the tuning *partition* rather than the process.

What it refuses
---------------
If any placeholder marker survives, the script reports them and exits non-zero
without writing. A manuscript with a visible marker must not reach an editor.

Usage
-----
    python scripts/finalize_manuscript.py --docx Filled.docx --out Submission.docx
    python scripts/finalize_manuscript.py --docx Filled.docx --check-only
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `_delete(paragraph)` |  |
| `scaffolding_report(doc)` |  |
| `strip(doc)` | Remove notes and everything from the first appendix heading onward. |
| `main()` |  |

### `scripts/fracatlas_fingerprint.py`

68 lines.

```text
Fingerprint of a FracAtlas copy, and comparison with the audited copy.

The copy audited on 18 November 2026 (uploaded by the author) is recorded in
data/fracatlas_reference_fingerprint.json as one truncated SHA-1 per file.
A run on another copy (for example a Kaggle mirror) calls --check to state,
with numbers, whether it used the same files and the same dataset.csv.

    python scripts/fracatlas_fingerprint.py --root data/FracAtlas --make ref.json
    python scripts/fracatlas_fingerprint.py --root data/FracAtlas --check ref.json --out report.json
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `sha1_12(path: Path)` |  |
| `fingerprint(root: Path)` |  |
| `compare(ref: dict, got: dict)` |  |
| `main()` |  |

### `scripts/generate_figures.py`

290 lines.

```text
Generate every publication figure from executed results.

Reads only files written by the pipeline. If a required input is absent the
figure is skipped and reported, never approximated.

Usage
-----
    python scripts/generate_figures.py --config configs/fracatlas_efficientnet_b0.yaml
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `load_json(p: Path)` |  |
| `main()` |  |

### `scripts/get_pretrained_weights.py`

196 lines.

```text
Fetch, verify and convert the ImageNet weights used by the study.

EfficientNet-B0 and ResNet-50 use the timm release files hosted on GitHub
(the same files as the CPU run of 18 November 2026, checked by SHA-256).
The EfficientNet-B0 file uses timm's key names; it is mapped to torchvision's
layout tensor by tensor, in order, with every shape checked. VGG16 uses the
torchvision IMAGENET1K_V1 file.

Usage
-----
    python scripts/get_pretrained_weights.py --out weights
Writes <out>/WEIGHTS.json with, per architecture: the path to pass as
``model.weights_path`` (or null if the file could not be obtained), the source
URL, the SHA-256 of the downloaded file and a content digest of the tensors.
The exit code is 0 even when a file is missing: the caller decides.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `file_sha256(path: Path)` |  |
| `state_dict_digest(sd: dict)` | SHA-256 over names, shapes and values; independent of the file format. |
| `timm_efficientnet_b0_to_torchvision(src: dict)` | Rename timm's EfficientNet-B0 tensors to torchvision's names. |
| `download(url: str, dest: Path, timeout: int=120)` | Fetch a file. An interrupted transfer is continued from the bytes already on disk at the next call (HTTP Range), so a slow or unstable connection does not have to deliver 500 MB in one piece. |
| `obtain(arch: str, out: Path, retries: int=6)` |  |
| `main()` |  |

### `scripts/gradcam_analysis.py`

240 lines.

```text
Grad-CAM: example cases for the figures, and localisation against boxes.

Two outputs, both from one frozen checkpoint and one prediction file:

1. Example cases. The four cases chosen by the fixed rule of
   src.explainability.select_representative_cases (most confident true
   positive and true negative, worst false positive and false negative), plus
   ``--n-random`` cases per category drawn with a fixed seed, so the reader is
   not shown extreme cases only. Each case is exported as a display image
   (original aspect ratio) and the raw Grad-CAM map; figures are composed
   later from these files.

2. Localisation ("pointing game"). For every fractured image that has at
   least one annotated fracture box, the Grad-CAM map is compared with the
   union of the boxes: does the maximum of the map fall inside a box (hit),
   and which share of the map's mass lies inside (energy). The share of the
   image covered by the boxes is stored as well: it is the hit rate expected
   from a map that points at random.

Boxes are read from YOLO text files (class, x centre, y centre, width, height,
all relative to the image), so they apply to the square model input directly.

Usage
-----
    python scripts/gradcam_analysis.py --config cfg.yaml --checkpoint best.pt         --predictions predictions/all.csv --model efficientnet_b0 --split test         --threshold-from metrics/efficientnet_b0_eval.json --out gradcam --tag internal         --labels-dir data/FracAtlas/Annotations/YOLO --label-class 0
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `read_boxes(label_file: Path, label_class: int)` | Boxes of one class as (x centre, y centre, width, height), relative. |
| `boxes_to_mask(boxes: list[tuple[float, float, float, float]], size: int)` | Union of the boxes on a size x size grid; every box covers at least one pixel. |
| `localisation_scores(cam: np.ndarray, mask: np.ndarray)` | Pointing-game hit, distance of the maximum to the boxes, and energy share. |
| `pick_cases(y: np.ndarray, p: np.ndarray, thr: float, n_random: int, seed: int=42)` |  |
| `main()` |  |

### `scripts/hardware_subgroup.py`

68 lines.

```text
Test performance with and without orthopaedic hardware in the image.

In FracAtlas's dataset.csv, 97 of the 99 images flagged `hardware = 1` are
labelled fractured, so an implant is almost a proxy for the positive class.
This script re-scores every model on the test images without hardware, at the
thresholds frozen on validation (from all_models.json), with the same
class-stratified bootstrap as the main results.

Usage
-----
    python scripts/hardware_subgroup.py --results results/fracatlas_efficientnet_b0         --csv /path/to/FracAtlas/dataset.csv
Writes metrics/hardware_subgroup.json.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `main()` |  |

### `scripts/inspect_flagged_pairs.py`

102 lines.

```text
Second look at the cross-partition pairs listed by the near-duplicate audit.

The audit compares 32 x 32 thumbnails, so a border artefact can push a true
copy just below the same-picture cutoff. This script compares each listed pair
at full resolution (central 80 %, shifts up to 4 pixels), names the pairs whose
interior correlation reaches --copy-corr, and re-scores the test set without
the test-side member of those pairs.

Usage
-----
    python scripts/inspect_flagged_pairs.py --results results/fracatlas_efficientnet_b0         --root /path/to/FracAtlas
Writes metrics/flagged_pairs_full_resolution.json and
metrics/sensitivity_cross_partition_copy.json.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `interior_correlation(a: np.ndarray, b: np.ndarray, shift: int=4)` |  |
| `main()` |  |

### `scripts/journal_analysis.py`

538 lines.

```text
Every analysis of ANALYSIS_PLAN.md that the training pipeline does not write itself.

Reads a results folder produced by scripts/run_journal.py and writes
<results>/journal_summary.json: seed variability, external paired comparisons
(patient-level bootstrap), calibration, the pre-specified subgroups, the
shortcut analysis, and Grad-CAM localisation with intervals. Values that the
pipeline already computed (primary metrics and their intervals) are copied
from its own files and recomputed here as a cross-check; a disagreement stops
the script.

    python scripts/journal_analysis.py --results results         --fracatlas-csv /data/FracAtlas/dataset.csv
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `holm(pvalues: dict[str, float])` | Holm step-down adjusted p values. |
| `spread(values)` | Mean, range and values over training seeds. A standard deviation is given from three seeds on (analysis plan, amendment of 29 November 2026): from two values it is not a description of variability. |
| `operating_metrics(y, p, thr)` | compute_metrics plus the negative predictive value and the four counts. |
| `_group_index(groups)` |  |
| `cluster_bootstrap(stat, n: int, groups, n_boot: int=N_BOOT, seed: int=SEED)` | Bootstrap replicates of ``stat(idx)``; whole groups are resampled when given. |
| `interval(reps: np.ndarray)` |  |
| `_auc(y, p)` |  |
| `auc_difference(y, pa, pb, groups=None, n_boot: int=N_BOOT, seed: int=SEED)` | ROC-AUC of a minus ROC-AUC of b on the same cases, bootstrap interval and p value. |
| `calibration(y, p, n_bins: int=10)` | Brier score, calibration intercept and slope, and a reliability table. |
| `subgroup_row(y, p, thr, groups, label: str, n_boot: int=N_BOOT)` |  |
| `rate_with_ci(flags, groups, n_boot: int=N_BOOT)` |  |
| `find_runs(res: Path)` | {architecture: {training seed: run folder}}; the primary seed is read from the record. |
| `stem(path: str)` | File name without folder and extension, for paths written on Linux or on Windows. |
| `load_internal(run: Path, arch: str)` |  |
| `load_external(run: Path)` |  |
| `close(a, b, tol=1e-09)` |  |
| `analyse(res: Path, fracatlas_csv: Path \| None, n_boot: int=N_BOOT)` |  |
| `main()` |  |

### `scripts/make_synthetic_data.py`

139 lines.

```text
Build a tiny SYNTHETIC stand-in for FracAtlas and GRAZPEDWRI-DX.

Purpose: an end-to-end smoke test of scripts/run_all.sh on a machine without
the real datasets (or without network access). It reproduces the two layouts
and the two properties that broke the original pipeline:

* FracAtlas layout: images/Fractured/*.jpg, images/Non_fractured/*.jpg, 8-bit,
  ~18% positive, no patient identifier, plus dataset.csv (column `fractured`).
  It also reproduces the defects of the public release that the loader must
  survive: non-fractured files that sit in BOTH class folders, and files
  whose JPEG stream is truncated (they open, then fail to decode).
* GRAZPEDWRI-DX layout: images/<patient>_<study>_<n>_<proj>.png in 16-BIT,
  ~67% positive, several images per patient, dataset.csv with a
  fracture_visible column (1 or empty).

A "bone" is a bright bar; a "fracture" is a dark oblique gap across it.
NOTHING produced from these images may ever be reported as a result.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `radiograph(rng, fractured: bool, size: int=96, return_box: bool=False)` | A synthetic image; with ``return_box`` also the fracture box (x centre, y centre, width, height, relative), or None. |
| `yolo_line(cls: int, box)` |  |
| `main()` |  |

### `scripts/mutation_test.py`

489 lines.

```text
Mutation testing for the analysis pipeline.

Rationale
---------
A passing test suite proves only that the tests agree with the code, not that
the code is correct. Mutation testing inverts the question: deliberately inject
a defect, then check whether any test notices. A mutant that survives marks a
class of error the suite cannot detect.

We target defects that would corrupt a reported scientific result rather than
merely crash: leakage between partitions, threshold selection on the wrong
data, an anti-conservative variance estimate, a metric computed from the wrong
confusion-matrix cells. These are the failures that produce a publishable-looking
number that happens to be wrong.

Usage
-----
    python scripts/mutation_test.py                 # full campaign (58 mutants)
    python scripts/mutation_test.py --module statistics
    python scripts/mutation_test.py --json results/metrics/mutation_testing.json
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `class Mutant` |  |
| `run_suite(timeout: int=300)` | Return (all_passed, seconds). -x stops at the first failure. |
| `purge_bytecode(src: Path)` | Delete the cached bytecode of one source file. |
| `restore_file(backup: Path, src: Path)` | Put the original source back AND drop its cached bytecode. |
| `count_tests()` | Number of tests pytest collects, so the paper's count is measured. |
| `restore_stray_backups()` | Undo any mutation left behind by an interrupted run. |
| `main()` |  |

### `scripts/probe_datasets.py`

273 lines.

```text
Look at the two data sets before a long run and say what was found.

A run of several days must not discover on its second day that the external
cohort is laid out differently from what the code expects. This script reads
the copies that are on this computer, with the functions the run itself uses:

* FracAtlas: is it the copy that was audited (file by file)?
* GRAZPEDWRI-DX: PNG files and how duplicates were resolved, the columns of
  dataset.csv, labels and patients among the files that exist, the YOLO
  fracture boxes and their class id;
* a spread sample of the external images is decoded and cached by
  scripts/cache_external.py and compared, tensor by tensor, with the originals;
* the external manifest is built from that sample cache.

    python scripts/probe_datasets.py --frac-root data/FracAtlas         --ext-root data/GRAZPEDWRI-DX --scratch check/probe --out check/data_probe.json

Exit status 0: the run can read both data sets. 1: it cannot (see "problems").
Differences from the published descriptions are listed under "notes"; they do
not stop a run, they are reported in the paper.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `layout(root: Path, max_depth: int=4, max_dirs: int=80)` | The folders below ``root`` with what they hold, by file extension, and three example names each. Enough to see how a copy is laid out without having it. |
| `small_text_files(root: Path, names=('meta.yaml', 'data.yaml', 'meta.json'), limit: int=3000)` |  |
| `probe_fracatlas(root: Path, problems: list[str], notes: list[str])` |  |
| `probe_grazpedwri(root: Path, scratch: Path, sample: int, problems: list[str], notes: list[str])` |  |
| `main()` |  |

### `scripts/recheck_paper.py`

129 lines.

```text
Independent recheck of the numbers printed in the filled paper.

Recomputes the headline values from the raw prediction file and the training
records with plain scikit-learn and SciPy (not with src.statistics, which
produced them), and checks that each value appears in the text of the compiled
PDF. Exit code 1 if any value is missing or disagrees.

Usage
-----
    python scripts/recheck_paper.py --results results/fracatlas_efficientnet_b0         --r50 results/fracatlas_resnet50 --pdf paper_filled.pdf
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `delong_p(y, a, b)` | DeLong (1988) from its O(mn) definition; independent of src.statistics. |
| `main()` |  |

### `scripts/run_journal.py`

370 lines.

```text
Journal run: every experiment of the manuscript, in order of need.

Order: what the paper cannot do without comes first (primary seed of the three
networks, classical baselines, paired statistics, external test), then the
figures and the Grad-CAM analyses, then the further training seeds. A failed
stage is recorded and the run goes on with every stage that does not depend on
it; nothing is ever filled in for a stage that did not run. The status of
every stage is written to <work>/JOURNAL_STATUS.json after each stage.

    python scripts/run_journal.py --frac-root /data/FracAtlas         --ext-root /data/GRAZPEDWRI-DX --work results

``--epochs`` and ``--head-only-epochs`` exist for self-tests only. A run that
uses them is marked ``protocol_overrides`` in the status file and must never
be reported.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `discover_yolo_labels(root: Path, class_name: str='fracture', default_class: int=3)` | Find the YOLO label files below ``root`` and the id of ``class_name``. |
| `seed_plan(archs, seeds)` | Order of the further trainings: every seed of the first network, then every seed of the second, and so on. The networks come in the order given (the primary network first, the costliest last), so a run that has to be stopped for lack of time holds complete sets of seeds for the networks it reached, not an incomplete set for every network. The trainings are independent of each other: the order changes no result. |
| `class Journal` |  |
| `Journal.hours(self)` |  |
| `Journal.say(self, text: str)` |  |
| `Journal.record(self, name: str, state: str, **extra)` |  |
| `Journal.stage(self, name: str, sentinel: Path \| None, cmd: list[str], needs: tuple[Path, ...]=(), ove...)` | Run one stage. True when its output exists afterwards. |
| `make_config(base_yaml: Path, dest: Path, *, data_root: Path, output_dir: Path, weights_path: str \| ...)` |  |
| `main()` |  |

### `scripts/summarise_multiseed.py`

87 lines.

```text
Summarise the multi-seed study (CLAIM item 30: sensitivity to initialisation).

Every seed is trained on the SAME partition (the split uses the config seed);
only initialisation, dropout and batch order change. For each seed the
threshold is re-selected on that model's validation predictions, then the test
partition is scored, exactly as for the primary run.

    python scripts/summarise_multiseed.py --config configs/fracatlas_efficientnet_b0.yaml

Reads   <output_dir>/predictions/<arch>.csv            (primary seed)
        <output_dir>_seed*/predictions/<arch>.csv      (further seeds)
Writes  <output_dir>/metrics/multiseed_summary.json
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `one_run(run_dir: Path, arch: str, cfg)` |  |
| `spread(values: list[float])` |  |
| `main()` |  |

## local_run/

Launcher for a run on one Windows computer.

### `local_run/run_local.py`

625 lines.

```text
Run the fracture study on this computer. No graphics card is needed, only time.

    python run_local.py check     tests, a rehearsal on synthetic images, download of the
                                  ImageNet weights, unpacking and checking of the two data
                                  sets, speed of this computer (30 to 60 minutes)
    python run_local.py run       the study itself (several days on a laptop; the check prints an estimate)
    python run_local.py pack      pack again what exists in the results folder

Both commands can be stopped and started again: finished work is kept.
The start files 1_CHECK.bat and 2_RUN.bat call this script.

Folders, all next to this file:
    fracture-cdss\   the study code
    data\            put the two data sets here (zip files or unpacked folders)
    results\         what the study writes
    check\           what the check writes
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `say(text: str='')` |  |
| `class Stop(Exception)` | A condition the user can fix; the message says how. |
| `stop(message: str)` |  |
| `free_gb(path: Path)` |  |
| `keep_awake()` | Windows only. Ask the system not to go to sleep while this program runs (idle timer only; closing the lid still suspends the computer), and switch off the console's "QuickEdit" selection, which holds back the output of a program after a mouse click in its window until a key is pressed. |
| `read_json(path: Path)` |  |
| `unpack_zips()` | Unpack every zip in data\ once, into data\<name>_unpacked\. |
| `find_fracatlas()` |  |
| `table_header(path: Path)` | Columns of a metadata table and how the file is written, read with the study's own reader (byte-order mark, separator and blanks are handled). |
| `find_grazpedwri()` | The folder that holds dataset.csv and the PNG radiographs. It is recognised by its content (a dataset.csv with the pictures below it), then its columns are checked; what was seen is always said. |
| `describe_data_folder(out: Path, max_depth: int=4)` | Write what the data folder contains (folders, files by extension, first line of every small table): enough to see a layout without having it. |
| `locate_data()` |  |
| `stream(cmd: list[str], watch: Path \| None=None)` | Run a command and show its lines. With ``watch`` (a results folder), new training lines written to the log files below it are shown as well; lines that were there before this start are not repeated. |
| `environment()` |  |
| `measure_speed()` | Seconds per training step (32 images, forward and backward) for each network, measured here, and the duration of the study that follows from it with the epoch counts of the earlier CPU run, in the order of the run: first the primary analysis (seed 42, three networks), then the further training seeds, one network after the other. |
| `pack(work: Path, name: str, extra: tuple[Path, ...] \| list[Path]=())` | Zip what has to be sent, in parts small enough to attach to a message. |
| `write_status(work: Path, rc, t0: float, frac=None, ext=None, kind: str='run', more: dict \| None=None)` |  |
| `cmd_check()` |  |
| `cmd_run()` |  |
| `main()` |  |

### `local_run/setup_env.py`

66 lines.

```text
Install the Python packages of the study into the folder "venv" (once).

Called by _setup.bat with the Python of that folder. Nothing is installed
outside the folder: deleting "venv" removes everything again.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `pip(*args: str)` |  |
| `imports_ok()` |  |
| `main()` |  |

## analysis/

Post hoc tables and the figures of the article.

### `analysis/derive_paper_numbers.py`

484 lines.

```text
derive_paper_numbers.py
=======================

Purpose
-------
Post hoc tables and helper tables for the figures of the manuscript.

The planned analyses of ANALYSIS_PLAN.md are computed by the pipeline and by
``scripts/journal_analysis.py`` (output: ``results/journal_summary.json``).
This script adds what the plan does not list, and prepares flat tables:

  1. a per-seed and an across-seed table of internal and external performance
     (three architectures x five training seeds), collected from the files of
     the pipeline;
  2. bootstrap intervals for the calibration measures and the points of the
     reliability diagrams (the point estimates equal those of the planned
     analysis);
  3. POST HOC: a sensitivity analysis that removes from the internal test
     partition every image that the near-duplicate audit paired with a
     training or validation image;
  4. the pre-specified external subgroups of the primary network, copied
     from ``results/journal_summary.json`` into a flat table;
  5. POST HOC: the pooled and within-stratum (cast, examination type) external
     ROC-AUC of all 15 runs;
  6. POST HOC: the operating points on the external cohort, including, for
     description only, the threshold that would have been Youden-optimal on
     the external data.

Nothing here trains a model or touches an image.  The only inputs are the
prediction tables (``predictions/*.csv``), the metrics files
(``metrics/*.json``) and the GRAZPEDWRI-DX metadata table copied by the
pipeline (``external_dataset.csv``).  The script is therefore fast (about one
minute on a laptop) and can be rerun by a reader who has only the ``results/``
folder of this repository.

Usage
-----
    python analysis/derive_paper_numbers.py --results results --out results/derived

Outputs (all inside ``--out``)
------------------------------
    seeds_per_run.csv              one row per architecture x training seed
    seeds_aggregate.csv            mean, SD, min, max across the five seeds
    calibration.csv                calibration metrics with bootstrap intervals
    calibration_curves.csv         binned reliability-curve points (for Fig. 4)
    near_duplicate_sensitivity.json
    external_subgroups.csv
    external_operating_points.json
    external_strata_all_runs.csv   pooled and within-stratum external ROC-AUC of all 15 runs
    paper_numbers.json             flat dictionary of the numbers quoted in the text

Statistical conventions (identical to the pipeline wherever both compute the
same thing)
--------------------------------------------------------------------------
* Internal test partition: images are treated as independent; intervals are
  95 % percentile intervals from 2,000 class-stratified bootstrap resamples.
* External cohort: several images belong to one patient, so the resampling
  unit is the patient (cluster bootstrap, 1,000 resamples).  It is implemented
  with integer resampling weights, which is algebraically the same as
  physically duplicating the rows of a resampled patient.
* All random draws use the fixed seed ``BOOT_SEED`` so that the tables are
  reproduced exactly.
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `run_dir(arch: str, seed: int)` | Folder name used by the pipeline for one architecture and one training seed. |
| `stem_of(path: str)` | File stem of a Windows path stored in a prediction table (the runs were made on Windows). |
| `load_json(path: str)` |  |
| `binary_metrics(y: np.ndarray, p: np.ndarray, thr: float, w: Optional[np.ndarray]=None)` | Sensitivity, specificity, accuracy and precision at a threshold (optionally weighted). |
| `logit(p: np.ndarray)` |  |
| `fit_logistic(x: Optional[np.ndarray], y: np.ndarray, offset: Optional[np.ndarray]=None, w: Optional[...)` | Unpenalised logistic regression by Newton-Raphson (IRLS). |
| `calibration_metrics(y: np.ndarray, p: np.ndarray, w: Optional[np.ndarray]=None, n_bins: int=10)` | Brier score, calibration intercept and slope, expected calibration error. |
| `reliability_points(y: np.ndarray, p: np.ndarray, n_bins: int=10)` | Points of the reliability diagram: equal-width bins, mean probability versus observed rate. |
| `percentile_ci(values, level: float=0.95)` |  |
| `stratified_boot(y: np.ndarray, p: np.ndarray, stat: Callable, n_boot: int, rng: np.random.Generator)` | Class-stratified bootstrap for independent images (internal test partition). |
| `cluster_boot(y: np.ndarray, p: np.ndarray, groups: np.ndarray, stat: Callable, n_boot: int, rng: np....)` | Cluster (patient-level) bootstrap implemented with integer weights. |
| `auc_stat(y, p, w)` |  |
| `load_internal(results: str, arch: str, seed: int)` | Validation and test predictions of one run (columns: split, stem, y_true, y_prob). |
| `load_external(results: str, arch: str, seed: int, meta: pd.DataFrame)` | External predictions of one run joined to the GRAZPEDWRI-DX metadata table. |
| `internal_eval(results: str, arch: str, seed: int)` | Internal test metrics and bootstrap intervals of one run, as written by the pipeline. |
| `seeds_tables(results: str)` | Collect, for every run, what the pipeline wrote; then aggregate across training seeds. |
| `calibration_tables(results: str, meta: pd.DataFrame)` | Calibration of the primary-seed networks on the internal test partition and the external cohort. |
| `near_duplicate_sensitivity(results: str)` | Internal test performance after removing test images that have a near-identical twin outside the test partition. |
| `external_subgroups(results: str, meta: pd.DataFrame)` | Pre-specified subgroups of the external cohort, copied from results/journal_summary.json. |
| `external_operating_points(results: str, meta: pd.DataFrame)` | Operating points of the primary network on the external cohort. |
| `external_strata_all_runs(results: str, meta: pd.DataFrame)` | External ROC-AUC of every run within the two strata that matter most for the interpretation. |
| `main()` |  |

### `analysis/make_figures.py`

345 lines.

```text
make_figures.py
===============

Draws every figure of the manuscript and of the supplementary file from the
result files only (no image data and no model are needed).

    python analysis/make_figures.py --results results --derived results/derived --out paper/figures

Run ``analysis/derive_paper_numbers.py`` first: three figures read its tables.

Main-text figures
    Fig1.pdf  flow of images from the two public releases to the analysis
    Fig2.pdf  ROC curves, (a) internal test partition, (b) external cohort
    Fig3.pdf  internal and external ROC-AUC of every run (3 architectures x 5 training seeds)
    Fig4.pdf  (a) reliability diagram, (b) external ROC-AUC by subgroup
    Fig5.png  Grad-CAM examples (the pipeline's own panel with its heading line cropped off)
Supplementary figures
    FigS1.pdf training curves
    FigS2.pdf precision-recall curves
    FigS3.pdf reliability diagrams of the three networks

House rules followed (Journal of Medical Systems, Springer): no title inside a
figure, sans-serif lettering of 8 to 10 pt at the final width of 174 mm,
lower-case panel letters, and every series distinguishable without colour
(line style or marker shape differ as well).
```

| Function or class | Purpose (first line of its docstring) |
|---|---|
| `set_style()` | Matplotlib settings shared by all figures. |
| `letter(ax, s: str)` | Bold lower-case panel letter outside the top-left corner of an axes. |
| `read_json(path: str)` |  |
| `fig1_flow(results: str)` | Flow diagram.  Every count is read from the training and external result files. |
| `fig2_roc(results: str)` | ROC curves of the primary analysis (training seed 42). |
| `fig3_seeds(derived: str)` | ROC-AUC of every run with its 95 % interval: filled = internal test, open = external. |
| `fig4_calibration_subgroups(derived: str)` | (a) reliability diagram of the primary network; (b) its external ROC-AUC within the pre-specified subgroups. |
| `fig5_gradcam(results: str, out_png: str)` | Crop the heading line off the Grad-CAM panel written by the pipeline (journal rule: no title in a figure). |
| `figS1_training(results: str)` |  |
| `figS2_pr(results: str)` |  |
| `figS3_reliability(derived: str)` |  |
| `main()` |  |

## tests/

Test suite.

### `tests/test_audit_fixes.py`

186 lines.

```text
Regression tests for the defects found in the November 2026 review.

Each test fails on the code as it was submitted for review and passes after
the fix, so a reintroduced defect is caught.
```

10 test functions: `test_16bit_png_is_rescaled_not_clipped`, `test_8bit_image_is_unchanged`, `test_texture_baseline_reads_16bit`, `test_vgg_head_is_global_average_pooled`, `test_cluster_bootstrap_is_wider_for_correlated_images`, `test_near_duplicate_audit_finds_a_copied_image`, `test_early_stopping_never_fires_before_backbone_is_unfrozen`, `test_evaluate_writes_paired_comparisons`, `test_collect_refuses_misaligned_predictions`, `test_external_test_end_to_end_on_16bit_patient_data`.

### `tests/test_deterministic_kills.py`

77 lines.

```text
Deterministic replacements for two tests whose verdict depended on chance.

Re-running the mutation campaign in a fresh environment (18 Nov 2026) left M20
alive although the campaign of 9 Nov had killed it. Its only killing test
built an UNSEEDED, untrained network and accepted "the map peaks at 1 OR is
identically zero". The rectified Grad-CAM map of a random network is
identically zero in roughly one draw in four, so the unnormalised map of the
mutant passed whenever both draws came out empty. The kill of M19 rested on the
same kind of draw. A mutation score that depends on the state of a random
number generator is not a measurement.

The tests below use a network whose weights are written by hand, so the
expected map is known exactly and no random number is involved.
```

2 test functions: `test_gradcam_rectifies_negative_evidence_on_a_hand_built_network`, `test_gradcam_normalises_a_non_empty_map_on_a_hand_built_network`.

### `tests/test_fill_placeholders.py`

367 lines.

```text
The paper is filled by a program, so the program is tested.

A generated sentence that contradicts its own table is worse than an empty
placeholder. Each rule that turns numbers into words is checked here against
hand-written result files covering the cases that change the wording.
```

23 test functions: `test_values_are_read_not_rounded_by_hand`, `test_best_epoch_is_reported_one_based`, `test_latency_is_filled_only_from_a_cpu_measurement`, `test_holm_adjustment_is_step_down_and_monotone`, `test_significance_sentence_separates_significant_from_not`, `test_significance_sentence_reports_a_baseline_that_beats_the_model`, `test_significance_sentence_when_nothing_is_significant`, `test_exclusion_sentence_states_measured_counts`, `test_exclusion_sentence_reports_copies_of_one_radiograph`, `test_exclusion_sentence_flags_a_label_count_that_differs_from_the_paper`, `test_exclusion_sentence_when_the_release_is_clean`, `test_discussion_sentences_follow_the_numbers`, `test_discussion_sentences_do_not_claim_what_the_intervals_do_not_show`, `test_rank_phrase_covers_first_and_last`, `test_fill_escapes_plain_values_and_keeps_generated_latex`, `test_signed_numbers_get_a_true_minus_sign`, `test_fill_leaves_what_it_cannot_source_and_says_so`, `test_todo_notes_are_not_accepted_as_text`, `test_mutation_macros_come_from_the_record_and_survivors_are_flagged`, `test_old_mutation_record_does_not_overwrite_the_macros`, `test_copy_sentence_names_the_copy_and_the_effect_on_the_test_auc`, `test_copy_sentence_when_no_copy_remains_claims_none`, `test_hardware_sentence_reports_release_counts_and_both_networks`.

### `tests/test_journal_analysis.py`

233 lines.

```text
The analyses of ANALYSIS_PLAN.md that are computed after the run.
```

13 test functions: `test_holm_adjustment_matches_a_worked_example`, `test_operating_metrics_counts_and_negative_predictive_value`, `test_auc_difference_is_zero_for_identical_models_and_clear_for_different_ones`, `test_resampling_patients_gives_a_wider_interval_than_resampling_images`, `test_calibration_recovers_a_known_shift_and_a_known_overconfidence`, `test_subgroup_auc_is_withheld_below_ten_images_per_class`, `test_rate_with_interval_and_empty_input`, `test_whole_analysis_on_a_small_results_folder`, `test_a_threshold_that_is_not_the_frozen_one_stops_the_analysis`, `test_file_stem_is_read_from_linux_and_windows_paths`, `test_whole_analysis_accepts_predictions_written_on_windows`, `test_whole_analysis_reads_external_metadata_written_by_a_spreadsheet_program`, `test_spread_over_seeds_gives_a_standard_deviation_from_three_seeds_on`.

### `tests/test_journal_tools.py`

537 lines.

```text
Tools added for the journal run: external cache, Grad-CAM localisation,
pretrained-weight mapping and the FracAtlas fingerprint.
```

30 test functions: `test_cached_images_give_exactly_the_tensors_of_the_originals`, `test_cache_lists_an_undecodable_file_and_does_not_cache_it`, `test_cache_is_resumable_and_parallel_pass_gives_the_same_files`, `test_identical_copies_of_a_picture_are_accepted_and_counted`, `test_differing_copy_outside_the_release_folders_is_not_used`, `test_probe_caches_a_spread_sample_and_never_marks_the_cache_complete`, `test_a_half_written_cache_file_is_never_taken_for_a_finished_one`, `test_two_different_files_with_one_stem_are_refused`, `test_boxes_are_read_for_one_class_only_and_bad_lines_are_skipped`, `test_mask_covers_the_box_and_a_tiny_box_keeps_one_pixel`, `test_localisation_scores_hit_distance_and_energy`, `test_case_selection_keeps_the_rule_case_and_adds_distinct_random_ones`, `test_timm_efficientnet_tensors_are_renamed_in_order_and_shapes_are_enforced`, `test_state_dict_digest_depends_on_values_and_names_not_on_order`, `test_fingerprint_reports_a_changed_a_missing_and_an_extra_file`, `test_yolo_labels_are_found_and_the_class_id_comes_from_meta_yaml`, `test_derived_config_changes_only_what_was_asked`, `test_a_failed_stage_is_recorded_and_dependent_stages_are_skipped`, `test_cpu_description_is_a_non_empty_name_on_any_platform`, `test_interrupted_weights_download_continues_from_the_bytes_on_disk`, `test_download_starts_again_when_the_server_ignores_the_range`, `test_download_recovers_from_a_part_file_that_does_not_fit`, `test_metadata_table_is_read_whatever_program_wrote_it`, `test_sniffing_says_how_the_table_is_written`, `test_column_rule_ignores_letter_case_and_reports_a_missing_column`, `test_external_manifest_is_the_same_from_a_spreadsheet_export`, `test_cache_record_says_how_the_table_was_written`, `test_yolo_labels_split_into_sub_folders_are_counted_and_read`, `test_further_seeds_run_one_network_after_the_other`, `test_a_long_utf8_table_is_not_taken_for_another_encoding`.

### `tests/test_local_run.py`

374 lines.

```text
The package that runs the study on a personal computer (Windows start
files, local runner). Written 19 Nov 2026: the author has no GPU and runs the
study on a 4-core laptop over several days, so stops and restarts are normal
events and the files sent back must be small enough to attach to a message.
```

21 test functions: `test_zip_files_in_the_data_folder_are_unpacked_once`, `test_a_zip_that_writes_outside_its_folder_is_refused`, `test_unpacking_stops_before_the_disk_is_full`, `test_an_incomplete_download_is_named_as_such`, `test_data_sets_are_found_wherever_they_were_unpacked`, `test_external_data_set_is_recognised_whatever_program_wrote_its_table`, `test_unrecognised_table_is_shown_not_just_refused`, `test_incomplete_copy_is_named_as_incomplete`, `test_data_folder_description_lists_folders_and_first_bytes_of_tables`, `test_missing_data_stops_with_an_instruction`, `test_incomplete_external_copy_is_not_accepted`, `test_results_are_packed_in_parts_small_enough_to_attach`, `test_real_thresholds_are_those_of_the_two_releases`, `test_log_lines_from_before_this_start_are_not_shown_again`, `test_duration_estimate_reproduces_the_measured_cpu_run`, `test_start_files_are_plain_windows_batch_files`, `test_every_required_package_has_a_pinned_version`, `test_local_runner_prints_help_and_stops_when_the_code_is_missing`, `test_data_probe_reads_a_kaggle_style_copy_and_reports_differences`, `test_data_probe_reads_a_spreadsheet_export_with_labels_in_sub_folders`, `test_data_probe_refuses_an_external_copy_without_labels`.

### `tests/test_mutation_harness.py`

61 lines.

```text
The mutation harness must not leave a mutant running after removing it.

Python reuses a cached .pyc when the source file's modification time (in whole
seconds) and size match what the .pyc recorded. A mutant with the same length
as the original, written within the same second as its backup, satisfies both:
after the source is restored, the cached mutant bytecode is still used.
```

3 test functions: `test_python_keeps_running_a_removed_mutant_without_the_fix`, `test_restore_file_removes_the_mutant_for_real`, `test_suite_runs_write_no_bytecode_and_every_restore_goes_through_restore_file`.

### `tests/test_near_duplicate_sheet.py`

34 lines.

```text
The contact sheet of near-duplicate pairs must draw pairs that carry a
correlation, over more than one row.

Regression: the correlation label was stored in the variable that held the
row index, so the second image of the first pair raised IndexError on the
real FracAtlas run (the synthetic runs listed no pair with a correlation).
```

2 test functions: `test_sheet_with_correlations_spanning_several_rows_is_drawn`, `test_sheet_with_a_single_pair_is_drawn`.

### `tests/test_pipeline.py`

718 lines.

```text
Automated tests for the fracture-detection pipeline.

Run: pytest -v tests/
These are correctness tests, not performance tests. They must pass before any
experimental result is trusted.
```

65 test functions: `test_config_rejects_unknown_keys`, `test_config_rejects_impossible_splits`, `test_config_missing_file_raises`, `test_grouped_split_has_no_patient_leakage`, `test_split_sizes_are_approximately_right`, `test_split_is_deterministic_given_seed`, `test_every_split_contains_both_classes`, `test_dataset_rejects_missing_columns`, `test_dataset_returns_correct_tensor_shape`, `test_dataset_raises_informative_error_on_bad_image`, `test_zscore_normalisation_produces_zero_mean_unit_std`, `test_train_transforms_include_augmentation`, `test_model_output_shape_is_single_logit`, `test_unknown_architecture_raises`, `test_freezing_backbone_reduces_trainable_params`, `test_backward_pass_produces_gradients`, `test_perfect_classifier_gives_auc_one`, `test_confusion_matrix_entries_sum_to_n`, `test_metrics_undefined_auc_on_single_class`, `test_sensitivity_and_specificity_are_consistent_with_cm`, `test_bootstrap_ci_brackets_point_estimate`, `test_delong_identical_models_give_zero_difference`, `test_delong_detects_a_clearly_better_model`, `test_mcnemar_identical_predictions_give_p_one`, `test_threshold_selection_returns_value_in_range`, `test_gradcam_returns_normalised_map_matching_input`, `test_disable_inplace_activations_changes_modules`, `test_representative_case_selection_picks_correct_categories`, `test_grazpedwri_derives_labels_from_yolo_when_no_csv`, `test_grazpedwri_prefers_dataset_csv_over_yolo`, `test_grazpedwri_groups_images_by_patient`, `test_grazpedwri_wrong_class_id_changes_labels`, `test_grazpedwri_missing_root_raises`, `test_threshold_is_frozen_not_recomputed_on_external_data`, `test_auc_is_threshold_independent`, `test_delong_marginal_difference_is_not_significant`, `test_delong_null_calibration`, `test_delong_is_symmetric_under_model_order`, `test_verify_no_leakage_actually_detects_overlap`, `test_split_rejects_manifest_that_cannot_populate_both_classes`, `test_bootstrap_resamples_the_positive_class_with_replacement`, `test_bootstrap_preserves_class_prevalence`, `test_mcnemar_detects_asymmetric_disagreement`, `test_no_vertical_flip_in_training_augmentation`, `test_gradcam_map_is_non_negative_before_normalisation`, `test_gradcam_map_is_normalised_to_unit_peak`, `test_case_selection_picks_the_worst_false_negative`, `test_case_selection_picks_the_worst_false_positive`, `test_evaluate_selects_threshold_from_validation_not_test`, `test_external_test_reads_frozen_threshold_from_internal_eval`, `test_evaluate_records_threshold_provenance_in_output`, `test_inference_timing_discards_warmup_passes`, `test_baselines_are_class_balanced`, `test_random_forest_baseline_is_not_crippled`, `test_seeding_makes_numpy_reproducible`, `test_seeding_makes_torch_reproducible`, `test_seeding_makes_model_initialisation_reproducible`, `test_environment_capture_records_library_versions`, `test_training_aborts_on_detected_leakage`, `test_training_applies_positive_class_weighting`, `test_checkpoint_is_selected_on_best_validation_auc`, `test_roc_figure_plots_fpr_on_the_x_axis`, `test_model_comparison_figure_carries_error_bars`, `test_confusion_figure_labels_are_not_reversed`, `test_roc_and_confusion_figures_actually_render`.

### `tests/test_post_hoc_scripts.py`

62 lines.

```text
The post hoc analyses reported in the paper are programs, so they are tested.
```

2 test functions: `test_interior_correlation_separates_a_recropped_copy_from_another_exposure`, `test_hardware_subgroup_rescores_without_implants`.

### `tests/test_real_data_defects.py`

548 lines.

```text
Regression tests for the defects found in the November 2026 execution audit.

None of these defects was visible to the 79 earlier tests, to the 46-mutant
campaign or to the synthetic end-to-end run. They concern what the PUBLIC
RELEASES actually contain and what a GPU machine actually does:

* FracAtlas ships JPEG files whose stream is truncated (they open, then fail
  to decode) and two images that sit in both class folders;
* the multi-seed stage of run_all.sh called options that train.py did not have;
* latency was timed on "cuda if available" and reported as CPU inference;
* a checkpoint holding a NumPy scalar cannot be reloaded by torch >= 2.6;
* a PNG not listed in the GRAZPEDWRI-DX dataset.csv was read as a negative.

Each test fails on the code as uploaded and passes after the fix.
```

26 test functions: `test_truncated_jpeg_opens_but_does_not_decode`, `test_fracatlas_excludes_unreadable_images_and_lists_them`, `test_fracatlas_image_in_both_class_folders_is_kept_once_with_csv_label`, `test_fracatlas_folder_csv_conflict_is_excluded_not_guessed`, `test_fracatlas_without_csv_drops_the_ambiguous_image`, `test_real_fracatlas_csv_schema_is_understood`, `test_image_level_split_is_stratified_by_label_as_the_paper_states`, `test_grouping_still_applies_when_a_patient_has_several_images`, `test_grouped_split_rejects_a_partition_with_a_single_class`, `test_near_duplicate_audit_lists_the_pairs_it_counts`, `test_high_sensitivity_threshold_reaches_target_and_is_the_highest_one`, `test_high_sensitivity_point_is_selected_on_validation_not_test`, `test_external_test_excludes_and_lists_an_undecodable_image`, `test_external_test_applies_the_frozen_high_sensitivity_threshold`, `test_grazpedwri_ignores_png_files_that_dataset_csv_does_not_list`, `test_training_seed_changes_the_model_but_never_the_partition`, `test_train_cli_accepts_the_options_run_multiseed_passes`, `test_checkpoint_reloads_under_the_torch_default`, `test_training_record_carries_the_data_audit`, `test_latency_is_timed_on_the_cpu_whatever_the_machine_has`, `test_latency_record_names_device_and_threads`, `test_multiseed_summary_reports_the_spread_on_one_partition`, `test_download_lays_out_fracatlas_and_verifies_md5`, `test_download_rejects_an_archive_whose_md5_differs`, `test_download_resumes_a_partial_file`, `test_download_lays_out_grazpedwri_and_sets_unlisted_png_aside`.

### `tests/test_resume_and_local_weights.py`

170 lines.

```text
A multi-hour CPU run must survive a machine restart, and ImageNet weights
must load from a local file when torchvision's server cannot be reached.

Both were added on 18 Nov 2026 for the run on the real FracAtlas release in an
environment that restarted twice that day and blocks download.pytorch.org.
```

9 test functions: `test_interrupted_and_resumed_run_equals_an_uninterrupted_run`, `test_resume_after_early_stopping_does_not_train_further`, `test_resume_refuses_a_checkpoint_of_another_run`, `test_local_imagenet_weights_are_loaded_completely`, `test_a_weights_file_that_does_not_fit_is_refused`, `test_training_record_names_the_weights_and_their_hash`, `test_a_checkpoint_is_written_whole_or_not_at_all`, `test_checkpoint_write_waits_when_another_program_holds_the_file`, `test_damaged_resume_file_restarts_and_gives_the_uninterrupted_result`.

### `tests/test_same_picture_groups.py`

236 lines.

```text
Copies of one radiograph must never be split between partitions.

Measured on the 717 fractured images of FracAtlas (18 Nov 2026): 26 pictures
are stored two or three times under different image ids (55 images), and the
detection split distributed with the dataset puts the copies of 18 of them in
different partitions. A test image whose copy was trained on is not a test.
FracAtlas has no patient identifier, so these copies are the only grouping the
data allow; the loader finds them and the split keeps each group whole.
```

9 test functions: `test_identical_copies_are_grouped_and_different_pictures_are_not`, `test_a_slightly_altered_copy_is_grouped_through_the_correlation_rule`, `test_close_hashes_of_different_pictures_are_not_grouped`, `test_loader_gives_copies_one_group_key_and_reports_them`, `test_split_keeps_every_copy_group_whole_and_stays_stratified`, `test_training_stops_before_any_epoch_if_copies_were_split`, `test_identical_hash_of_different_pictures_is_not_grouped`, `test_audit_separates_copies_from_hash_collisions`, `test_hash_collisions_across_partitions_do_not_stop_training`.

