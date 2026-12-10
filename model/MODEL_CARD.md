# Model card: EfficientNet-B0 fracture classifier (training seed 42)

## Model

| | |
|---|---|
| File | `efficientnet_b0_best.pt` (16 MB), SHA-256 `d4a065cc6a33696933274d9aa5400f937e37d65e9d5a992fbf4e8f685e91586b` |
| Architecture | EfficientNet-B0 backbone, global average pooling, 128 units with ReLU, dropout 0.5, one output logit; 4,171,645 parameters |
| Initialisation | ImageNet-1k weights (timm `efficientnet_b0`, RandAugment recipe) |
| Training | FracAtlas training partition, 2,818 images (503 fractured); checkpoint of epoch 17, the epoch with the highest validation ROC-AUC (0.914) |
| Input | one radiograph resized to 224 x 224 pixels, grey level replicated to three channels, ImageNet normalisation |
| Output | one logit; the sigmoid of the logit is the probability of fracture |
| Operating threshold | 0.419, chosen on the validation partition (maximum of Youden's index) |
| Code version | commit `0b7ec9c` |

The file is a PyTorch checkpoint written by the training script of the
pipeline. Load it with the model builder of the pipeline (`src/models.py`).

## Intended use

Methodological research on the evaluation, transfer and reproducibility of
fracture classifiers. The weights are released so that the results of the
article can be verified.

## Out of scope

Any clinical use. The model is not a medical device. It has not been evaluated
prospectively. It must not be used to triage, diagnose or reassure a patient.

## Performance

Values in brackets are 95% confidence intervals.

| Cohort | Images | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| Internal test (FracAtlas) | 603 | 0.926 (0.898, 0.951) | 0.815 | 0.879 |
| External (GRAZPEDWRI-DX, paediatric wrist) | 20,327 | 0.716 (0.707, 0.725) | 0.927 | 0.221 |

Sensitivity and specificity are at the threshold 0.419 in both cohorts.

External performance within pre-specified subgroups (`results/journal_summary.json`):

| Subgroup | Images | Fractured | ROC-AUC |
|---|---|---|---|
| Initial examination | 10,861 | 42.0% | 0.588 (0.577, 0.598) |
| Follow-up examination | 9,466 | 94.9% | 0.505 (0.457, 0.554) |
| No cast | 14,551 | 55.1% | 0.633 (0.623, 0.643) |
| Cast present | 5,776 | 95.9% | 0.490 (0.450, 0.532) |
| Female | 8,285 | 58.2% | 0.721 (0.708, 0.734) |
| Male | 12,040 | 72.5% | 0.704 (0.691, 0.718) |

Internal test partition, pre-specified subgroups (`results/journal_summary.json`):

| Subgroup | Images | Fractured | ROC-AUC |
|---|---|---|---|
| Orthopaedic hardware: yes | 19 | 19 | not estimable (no image without fracture); 18 of 19 detected |
| Orthopaedic hardware: no | 584 | 89 | 0.915 (0.880, 0.945) |
| Region: hand | 222 | 62 | 0.863 (0.806, 0.915) |
| Region: leg | 342 | 44 | 0.944 (0.899, 0.978) |
| Region: hip | 55 | 11 | 0.955 (0.875, 1.000) |
| Region: shoulder | 50 | 8 | not estimated (fewer than 10 fractured images) |

No analysis by age or sex is possible on FracAtlas, which releases no demographic
variable.

Calibration: probabilities are too high on average, because the training loss
weights the fracture class. Internal calibration slope 0.84, external 0.42.

## Known failure modes

- The model gives high probabilities to images that show a cast. The pooled
  external ROC-AUC is inflated by this.
- Grad-CAM maps often peak on implants, cast edges or background. The maximum
  of the map lies inside an annotated fracture box in 13.9% of fractured
  internal test images and in 11.6% of fractured external images.
- The operating threshold does not transfer between cohorts. At the frozen
  threshold 87.8% of external images are flagged.
- Results change with the training seed. External ROC-AUC over five seeds:
  0.697 to 0.771.

## Before any further use

Validate on the target population, stratified by examination type and by the
presence of casts and implants. Recalibrate and select the threshold locally.
Monitor the rate of positive flags, which was about one image in four on the
internal test partition and almost nine in ten on the external cohort.

## Licence and citation

Weights: CC BY 4.0. Cite the article given in `CITATION.cff` and the FracAtlas
dataset.
