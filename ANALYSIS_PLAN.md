# Statistical analysis plan for the journal manuscript

Written and committed on 19 November 2026, **before** the GPU run and before any
result on the external cohort (GRAZPEDWRI-DX) existed. What was already known
on that date is stated, so the reader can tell planned from post hoc analyses.

## What was already known when this plan was written

* FracAtlas, CPU run of 18 November 2026, one training seed, EfficientNet-B0 and
  ResNet-50 only: internal test ROC-AUC 0.927 and 0.896; the association
  between orthopaedic hardware and the fractured label; one copy of a
  radiograph across training and test; Grad-CAM pointing at an implant.
  The hardware subgroup and the copy analysis were post hoc in that run and
  stay labelled post hoc.
* One Grad-CAM localisation result of that CPU model on the internal test set
  (hit rate 0.139, obtained while testing the script on 19 November 2026).
* Nothing about GRAZPEDWRI-DX beyond its published description and the column
  names of its `dataset.csv`.

## Design

Retrospective diagnostic accuracy study on two public data sets. Index test:
convolutional network output. Reference standard: the image-level fracture
label of each release (FracAtlas `fractured`; GRAZPEDWRI-DX `fracture_visible`).
Development on FracAtlas (70/15/15 image-level split, stratified, copies of one
radiograph kept together). GRAZPEDWRI-DX is used for external testing only.

## Models

EfficientNet-B0 (primary), ResNet-50, VGG16, logistic regression, random
forest. Primary analysis: training seed 42. Four further training seeds
(43 to 46) on the same partition describe run-to-run variability.

## Operating points (frozen before any test data are scored)

1. Youden threshold chosen on FracAtlas validation data.
2. Triage threshold: highest threshold with validation sensitivity >= 0.95.

Both are applied unchanged to the internal test set and to the external cohort.

## Primary endpoint

ROC-AUC of EfficientNet-B0 (seed 42) on (a) the internal test set and (b) the
external cohort, each with a 95% percentile bootstrap interval, 2,000
resamples. Internal: resampling stratified by class. External: resampling of
patients (cluster bootstrap), because one patient contributes several images.

## Secondary endpoints

* Sensitivity, specificity, positive and negative predictive value, accuracy,
  F1 and average precision at both operating points, with the same intervals.
* The other models, same metrics.
* Paired comparisons against EfficientNet-B0.
  Internal: DeLong test (ROC-AUC) and exact McNemar test (decisions).
  External: difference in ROC-AUC with a patient-level bootstrap interval and a
  bootstrap p value (DeLong ignores clustering), and McNemar as a descriptive
  check. Holm correction within each cohort and each family of tests.
* Seeds: mean, standard deviation and range of ROC-AUC, sensitivity and
  specificity over the five training seeds, per network, internal and external.
  Each seed uses its own validation-selected threshold.
* Calibration, internal and external: Brier score, calibration intercept and
  slope (logistic recalibration of the logit), reliability curve.
* Latency per image on CPU.

## Subgroups (all pre-specified here; descriptive, no adjustment)

Internal test set (FracAtlas `dataset.csv`): orthopaedic hardware (yes/no);
body region (hand, leg, hip, shoulder).

External cohort (GRAZPEDWRI-DX `dataset.csv`): sex; age group (under 6, 6 to
under 12, 12 and over, in years); projection; cast (yes/no); metal (yes/no);
osteopenia (yes/no); initial examination (yes/no).

For each subgroup: number of images and patients, prevalence, ROC-AUC with
interval (when both classes are present, at least 10 images of each),
sensitivity and specificity at the frozen Youden threshold.

Shortcut analysis: among images **without** a visible fracture, the
false-positive rate with and without cast, and with and without metal.

## Grad-CAM localisation (planned; one internal CPU result already seen)

For fractured images with at least one annotated fracture box (FracAtlas test
set; whole external cohort), per network, seed 42: pointing-game hit rate
(maximum of the map inside a box), hit rate with the 15-pixel tolerance of the
original pointing game (on the 224-pixel input), share of the map's mass
inside the boxes, and the share of the image covered by the boxes (hit rate of
a map that points at random). Intervals: bootstrap over images (internal) and
over patients (external).

## Rules

* No threshold, weight or hyperparameter is changed after test data are scored.
* Every number in the manuscript is written by a script from result files.
* Any analysis not listed here is reported as post hoc.
* A stage that did not run is reported as not run. Nothing is filled in.

## Amendment of 29 November 2026 (before any result of the study run existed)

Reason: the study is run on the author's laptop without a graphics card
(Intel Core i7-8650U, 4 cores), not on a GPU as assumed above. The speed
measured on that machine on 29 November 2026 gives about 125 hours for the
whole protocol, of which 58 hours for the four further seeds of VGG16.
No training on the real data had been started on that date, and no result on
the external cohort existed.

What changes:

* Order of execution only. The primary analysis (training seed 42, three
  networks, external test, Grad-CAM) runs first, as before. The further seeds
  then run one network after the other, EfficientNet-B0 first, ResNet-50
  second, VGG16 last, instead of one seed after the other. The trainings are
  independent, so the order changes no result.
* If the run is stopped for lack of time, the stopping point is decided by
  elapsed time, not by any result. Each network is then reported with the
  training seeds that were completed, and the manuscript states the number
  per network. A network with fewer than five seeds gets no standard
  deviation over seeds if fewer than three seeds were run.

What does not change: endpoints, models, hyperparameters, thresholds,
comparisons, subgroups and every rule above.
