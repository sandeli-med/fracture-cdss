# fracture-cdss

Code, analysis plan, result files and trained weights of the article

> Sandeli M, Kenidra B, Talbi H. Toward smart emergency radiology: a
> reproducible deep-learning pipeline for fracture detection on musculoskeletal
> radiographs with external testing. Submitted to *Journal of Medical Systems*.

**Research use only.** The model in this repository is not a medical device. It
has not been evaluated prospectively and must not be used for patient care. The
article explains why: the model does not transfer to a second population.

Code version of the run: `0b7ec9c` (`CODE_VERSION.txt`). The files in `src/`,
`scripts/`, `tests/`, `configs/` and `local_run/` are the files that were
executed, with the exceptions listed in `docs/CHANGES_FROM_EXECUTED_PACKAGE.md`
(scripts that built other documents are not published; none of them takes part
in the pipeline). Checksums of the published files: `docs/CODE_MANIFEST.sha256`.

---

## 1. What was done

| Step | Description |
|---|---|
| Task | Binary classification of a plain radiograph: fracture present or absent |
| Development data | FracAtlas (Bangladesh; hand, leg, hip, shoulder). 4,083 radiographs released, 59 undecodable files excluded, 4,024 analysed (719 fractured) |
| Partition | 70/15/15 at image level, stratified by label, split seed 42: 2,818 training, 603 validation, 603 internal test |
| External data | GRAZPEDWRI-DX (Austria; paediatric wrist). 20,327 radiographs of 6,091 patients, none excluded. Used only as a test set |
| Networks | EfficientNet-B0 (primary), VGG16, ResNet-50, ImageNet weights, identical classification head |
| Baselines | Logistic regression and random forest on hand-crafted features |
| Training | Head only for 10 epochs, then all layers, at most 50 epochs, Adam, early stopping on validation ROC-AUC, class-weighted loss, fixed hyperparameters |
| Seeds | Each network trained 5 times (training seeds 42 to 46) on the same partition. Seed 42 is the primary analysis |
| Threshold | Chosen on validation data (maximum of Youden's index), then frozen for the internal test partition and the external cohort |
| Statistics | 95% bootstrap intervals (2,000 resamples; patients resampled externally), DeLong and McNemar tests with Holm correction, calibration, pre-specified subgroups |
| Analysis plan | `ANALYSIS_PLAN.md`, written on 19 November 2026 before the study run, amended on 29 November 2026 |
| Hardware | One laptop, Intel Core i7-8650U, 4 threads, no GPU. Whole study: 123 hours |

## 2. Main results

Primary analysis (training seed 42). Values in brackets are 95% confidence intervals.

| | EfficientNet-B0 | VGG16 | ResNet-50 |
|---|---|---|---|
| Internal ROC-AUC (603 images) | 0.926 (0.898, 0.951) | 0.917 (0.885, 0.947) | 0.894 (0.859, 0.927) |
| Internal ROC-AUC, mean of 5 seeds (SD) | 0.926 (0.006) | 0.926 (0.007) | 0.910 (0.010) |
| External ROC-AUC (20,327 images) | 0.716 (0.707, 0.725) | 0.757 (0.747, 0.766) | 0.753 (0.744, 0.762) |
| External ROC-AUC, mean of 5 seeds (SD) | 0.740 (0.032) | 0.780 (0.016) | 0.759 (0.021) |
| External sensitivity / specificity at the frozen threshold | 0.927 / 0.221 | 0.656 / 0.751 | 0.780 / 0.512 |

What these numbers mean:

1. High internal performance did not transfer. The ROC-AUC of the primary model
   fell from 0.926 to 0.716 on the external cohort.
2. The operating threshold did not transfer. At the frozen threshold the primary
   model flagged 87.8% of all external images.
3. The pooled external ROC-AUC is inflated by casts. Among external images
   without a cast the ROC-AUC of the primary model is 0.633, among images with a
   cast it is 0.490, and on initial examinations it is 0.588. The same pattern
   holds in all 15 runs (`results/derived/external_strata_all_runs.csv`).
4. The random seed matters. External ROC-AUC of EfficientNet-B0 ranges from
   0.697 to 0.771 across five training seeds.
5. Orthopaedic hardware marks the label in the development data. In FracAtlas,
   97 of the 99 radiographs with hardware are labelled fractured, and all 19 in the
   internal test partition are. Without them the internal ROC-AUC of the primary
   model is 0.915. By body region it is 0.863 (hand), 0.944 (leg) and 0.955 (hip).
6. Grad-CAM maps rarely point at the fracture. The maximum of the map lies
   inside an annotated fracture box in 13.9% of fractured internal test images.

## 3. Repository layout

```
fracture-cdss/
├── README.md                    this file
├── ANALYSIS_PLAN.md             statistical analysis plan, written before the study run
├── CODE_VERSION.txt             version of the code that produced the results (0b7ec9c)
├── LICENSE                      MIT licence (code)
├── CITATION.cff                 how to cite
├── requirements.txt             packages of the pipeline
├── requirements-analysis.txt    packages of the two scripts in analysis/
├── pytest.ini                   test settings
│
├── src/                         library: data handling, models, training, evaluation, statistics, saliency
├── scripts/                     command-line scripts: the run, the planned analyses, figures, checks
├── configs/                     one configuration file per network
├── tests/                       test suite, 13 files, 226 tests
├── local_run/                   launcher for a run on one Windows computer (1_CHECK.bat, 2_RUN.bat)
├── data/                        how to obtain the data, checksums of the FracAtlas release
│
├── analysis/                    post hoc tables and the figures of the article
│   ├── derive_paper_numbers.py
│   └── make_figures.py
│
├── results/                     every file written by the run, unchanged
│   ├── README.md                description of each file and each field
│   ├── journal_summary.json     planned analyses, written by scripts/journal_analysis.py
│   ├── derived/                 tables written by analysis/derive_paper_numbers.py
│   ├── fracatlas_<network>[_seed<k>]/   one folder per training run (15 folders)
│   ├── gradcam/  configs/  local/  logs/
│   └── STATUS.json  JOURNAL_STATUS.json  WEIGHTS.json  ...
│
├── model/
│   ├── efficientnet_b0_best.pt  trained weights of the primary model (seed 42, epoch 17)
│   └── MODEL_CARD.md
├── paper/figures/               figures of the article, drawn by analysis/make_figures.py
├── environment/                 exact package versions of the study machine
└── docs/
    ├── CODE_GUIDE.md            every source file: its purpose and each of its functions
    ├── CODE_MANIFEST.sha256     checksums of the published code files
    ├── CHANGES_FROM_EXECUTED_PACKAGE.md   every difference from the package that was executed
    ├── DATA.md                  the two datasets, labels, exclusions, pretrained weights
    ├── REPRODUCE.md             how to repeat the analysis, step by step
    └── build_code_guide.py      writes CODE_GUIDE.md from the source files
```

Where to start reading the code: `docs/CODE_GUIDE.md`. The order of a run is in
`scripts/run_journal.py`. The statistics are in `src/statistics.py` and
`scripts/journal_analysis.py`.

## 4. Reproduce the tables and figures of the article (a few minutes, no data needed)

Everything in the article is computed from the files in `results/`. You need
Python 3.12 or later.

```bash
git clone https://github.com/sandeli-med/fracture-cdss.git
cd fracture-cdss
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux or macOS:  source .venv/bin/activate
pip install -r requirements.txt

# planned analyses (ANALYSIS_PLAN.md): writes results/journal_summary.json
python scripts/journal_analysis.py --results results --fracatlas-csv PATH/TO/FracAtlas/dataset.csv

# post hoc tables and the figures of the article
python analysis/derive_paper_numbers.py --results results --out results/derived
python analysis/make_figures.py --results results --derived results/derived --out paper/figures
```

`--fracatlas-csv` is needed only for the two subgroup analyses of the internal
test partition (orthopaedic hardware, body region). Without it the script runs
and leaves them out. The two scripts in `analysis/` need only the packages in
`requirements-analysis.txt`. All resampling uses fixed seeds.

## 5. Repeat the whole study from the raw data

See `docs/REPRODUCE.md` and `local_run/READ_ME_FIRST.txt`. In short: put the
two datasets into `local_run/data`, run `local_run/1_CHECK.bat` (tests, a
rehearsal on synthetic images, download of the ImageNet weights, speed
measurement), then `local_run/2_RUN.bat`. On the study laptop the full run took
123 hours: 31 hours for the primary analysis and 93 hours for the four further
training seeds of each network. A stopped run continues where it stopped.

## 6. Planned and post hoc analyses

`ANALYSIS_PLAN.md` fixes the endpoints, the operating points, the comparisons
and the subgroups. It was written after a preliminary single-seed run on the
development data and before any result on the external cohort existed; it
states what was known on that date.

| Analysis | Status | Written by |
|---|---|---|
| Internal and external metrics with intervals, both operating points | planned | pipeline, `scripts/journal_analysis.py` |
| Paired comparisons with Holm correction | planned | `scripts/journal_analysis.py` |
| Variability over five training seeds | planned | `scripts/journal_analysis.py` |
| Calibration (Brier score, intercept, slope, reliability curve) | planned | `scripts/journal_analysis.py` |
| External subgroups (sex, age group, projection, cast, metal, osteopenia, initial examination) | planned | `scripts/journal_analysis.py` |
| False-positive rate with and without cast or metal | planned | `scripts/journal_analysis.py` |
| Internal subgroups (orthopaedic hardware, body region) | planned | `scripts/journal_analysis.py --fracatlas-csv` |
| Grad-CAM localisation against annotated boxes | planned | `scripts/gradcam_analysis.py`, `scripts/journal_analysis.py` |
| Internal test without near-identical counterparts in training or validation | post hoc | `analysis/derive_paper_numbers.py` |
| External ROC-AUC of all 15 runs within cast and examination strata | post hoc | `analysis/derive_paper_numbers.py` |
| Threshold that is optimal on the external labels (description only) | post hoc | `analysis/derive_paper_numbers.py` |

## 7. Data

The datasets are not redistributed here. Both are public and licensed CC BY 4.0.

| Dataset | Reference | Download |
|---|---|---|
| FracAtlas | Abedeen et al., Scientific Data 10:521 (2023), doi:10.1038/s41597-023-02432-4 | https://doi.org/10.6084/m9.figshare.22363012 |
| GRAZPEDWRI-DX | Nagy et al., Scientific Data 9:222 (2022), doi:10.1038/s41597-022-01328-z | https://doi.org/10.6084/m9.figshare.14825193 |

`results/external_dataset.csv` is a copy of the metadata table of GRAZPEDWRI-DX
(`dataset.csv`, CC BY 4.0, Nagy et al.). It is included because the subgroup
analyses need it. The Grad-CAM example images in `results/gradcam/` and in
`paper/figures/Fig5.png` show radiographs from the two datasets under the same
licence. Details: `docs/DATA.md`.

## 8. Environment

| | |
|---|---|
| Machine | Laptop, Intel Core i7-8650U, 8 logical cores, 4 threads used, 34 GB memory, no GPU |
| System | Windows 11 |
| Python | 3.13.17 |
| Main packages | torch 2.15.0 (CPU), torchvision 0.29.2, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scikit-image 0.26.0, scipy 1.18.1, pillow 12.3.0 |
| Full list | `environment/pip_freeze_study_machine.txt`, `local_run/requirements-lock.txt` |
| Test suite before the run | 237 tests collected, 235 passed, 2 skipped (`results/local/pytest_report.txt`). This repository holds 226 of them, all of which passed; see `docs/CHANGES_FROM_EXECUTED_PACKAGE.md` |

## 9. Known limitations

- FracAtlas has no patient identifier. The split is at image level. Copies of
  one picture are kept in one partition by a hash rule, and a near-duplicate
  audit is reported, but leakage between partitions cannot be excluded.
- The external cohort is paediatric and wrist only. Neither dataset represents
  the population of a specific hospital.
- No prospective evaluation and no reader study were performed.

## 10. Use of AI tools

An AI assistant (Claude, Anthropic) helped to write and test the code, wrote
the two scripts in `analysis/`, checked reference metadata and helped to draft
the article, between August and December 2026. The study run reported in the
article was executed by the authors on the machine described above. Details are
given in Online Resource 1 of the article.

## 11. Citation and licence

Please cite the article (see `CITATION.cff`) and the two datasets. Code: MIT
licence. Result files, figures and trained weights: CC BY 4.0. The datasets
keep their own licences.

## 12. Contact

Mohamed Sandeli, Abdelhamid Mehri Constantine 2 University, Constantine,
Algeria. mohamed.sandeli@univ-constantine2.dz
