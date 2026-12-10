# Datasets

This directory is intentionally empty in version control. Run
`bash scripts/download_data.sh` to populate it.

## FracAtlas (primary — fracture classification)
- **Citation**: Abedeen, I., Rahman, M.A., Prottyasha, F.Z., Ahmed, T.,
  Chowdhury, T.M., Shatabda, S. "FracAtlas: A Dataset for Fracture
  Classification, Localization and Segmentation of Musculoskeletal
  Radiographs." *Scientific Data* 10, 521 (2023).
- **DOI**: 10.1038/s41597-023-02432-4
- **Data DOI**: 10.6084/m9.figshare.22363012
- **Contents**: 4,083 X-ray images; 717 fractured (922 fracture instances);
  3,366 non-fractured. Hand, leg, hip, shoulder.
- **Provenance**: 3 hospitals in Bangladesh; annotated by 2 expert
  radiologists and an orthopaedist, validated by a medical officer.
- **Licence**: CC BY 4.0
- **Expected layout**: `data/FracAtlas/images/{Fractured,Non_fractured}/*.jpg`
  and `data/FracAtlas/dataset.csv` (label source, column `fractured`)
- **Known defects of the release** (measured by the loader on your copy, never
  assumed): JPEG files with a truncated stream, and images stored in both
  class folders.

## GRAZPEDWRI-DX (external validation)
- **Citation**: Nagy, E., Janisch, M., Hržić, F., Sorantin, E., Tschauner, S.
  "A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine
  learning." *Scientific Data* 9, 222 (2022).
- **DOI**: 10.1038/s41597-022-01328-z
- **Contents**: 20,327 images, 10,643 studies, 6,091 patients (2008–2018,
  University Hospital Graz). 74,459 image tags; 67,771 labelled objects.
- **Licence**: CC BY 4.0
- **Role**: held-out external test set only. Never used for training or
  threshold selection.
- **Expected layout**: `data/GRAZPEDWRI-DX/images/*.png` (16-bit) and
  `data/GRAZPEDWRI-DX/dataset.csv` (columns `filestem`, `fracture_visible`).
  `scripts/download_data.py` builds it from the figshare archives.

## Datasets deliberately NOT used
- **MURA**: labels are study-level *normal/abnormal*, not fracture-specific.
  "Abnormal" includes hardware, degenerative change and lesions. Training a
  fracture detector on MURA is a label-definition error.
- **RSNA 2022 Cervical Spine**: this is a **CT** dataset (3,112 scans), not
  radiographs. It cannot be pooled with 2D X-rays.
