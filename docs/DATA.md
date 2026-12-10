# Data

Neither dataset is redistributed in this repository. Both are public,
de-identified and licensed CC BY 4.0. Cite the dataset articles when you use
them.

## 1. FracAtlas (development data)

- Article: Abedeen I, Rahman MA, Prottyasha FZ, Ahmed T, Chowdhury TM,
  Shatabda S. FracAtlas: a dataset for fracture classification, localization
  and segmentation of musculoskeletal radiographs. Scientific Data 10:521
  (2023). https://doi.org/10.1038/s41597-023-02432-4
- Download: https://doi.org/10.6084/m9.figshare.22363012
- Content: 4,083 radiographs (JPEG) of hand, leg, hip and shoulder from three
  hospitals and diagnostic centres in Bangladesh, with fracture boxes and masks.
  No patient identifier and no demographic variable are released.

How the study used it:

| Point | Value |
|---|---|
| Label | column `fractured` of `dataset.csv` |
| Files in the release | 4,085 image files for 4,083 image identifiers; `IMG0003375` and `IMG0003376` are present in both class folders |
| Fractured according to `dataset.csv` | 719 (the article of the dataset states 717) |
| Excluded | 59 files that cannot be decoded (truncated JPEG), all labelled not fractured. The list is in `results/fracatlas_efficientnet_b0/metrics/efficientnet_b0_training.json`, field `data_audit.excluded_unreadable` |
| Analysed | 4,024 images: 719 fractured, 3,305 not fractured |
| Partition | 2,818 training (503 fractured), 603 validation (108), 603 test (108); image level, stratified by label, split seed 42 |
| Copies of one picture | 93 groups (198 images) kept within one partition. Rule: 64-bit difference hash within 4 bits and correlation of 32 x 32 thumbnails of at least 0.98 |

Expected folder after unpacking:

```
FracAtlas/
├── dataset.csv
├── images/Fractured/*.jpg
├── images/Non_fractured/*.jpg
└── annotation folders (fracture boxes and masks)
```

## 2. GRAZPEDWRI-DX (external test data)

- Article: Nagy E, Janisch M, Hržić F, Sorantin E, Tschauner S. A pediatric
  wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning. Scientific
  Data 9:222 (2022). https://doi.org/10.1038/s41597-022-01328-z
- Download: https://doi.org/10.6084/m9.figshare.14825193
- Content: 20,327 wrist radiographs (16-bit PNG) from 10,643 studies of 6,091
  patients aged 0.2 to 19 years, University Hospital Graz, Austria, 2008 to
  2018, with a metadata table (`dataset.csv`) and object annotations.

How the study used it:

| Point | Value |
|---|---|
| Label | column `fracture_visible` of `dataset.csv`; 1 = fracture visible, empty = no visible fracture |
| Fractured | 13,550 of 20,327 images (66.7%) |
| Excluded | none |
| Patient identifier | column `patient_id`; used to resample patients in the bootstrap |
| Subgroup variables | `gender`, `age`, `projection`, `cast`, `metal`, `initial_exam`, `device_manufacturer` |
| Fracture boxes for the saliency analysis | YOLO label files, class `fracture` (class 3 in `meta.yaml`) |
| Role | test only; never used for training, model selection or threshold selection |

A copy of the metadata table is in `results/external_dataset.csv` because the
subgroup analysis in `analysis/derive_paper_numbers.py` needs it.

## 3. Pretrained weights

| Network | Source | SHA-256 of the file |
|---|---|---|
| EfficientNet-B0 | timm `efficientnet_b0` (RandAugment recipe), ImageNet-1k, `efficientnet_b0_ra-3dd342df.pth` | `3dd342dfa1fee25ae65e7bbdf8998cad6e45d6e77e69d580f0bd14d3eeb0b3f3` |
| ResNet-50 | timm `resnet50` (RandAugment and AugMix recipe), ImageNet-1k, `resnet50_ram-a26f946b.pth` | `a26f946bdcb2e618263d03d8b60b66a26f7788dbadc1940c315b2bf62020a3e7` |
| VGG16 | torchvision `vgg16` IMAGENET1K_V1, `vgg16-397923af.pth` | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` |

Download addresses are in `results/WEIGHTS.json`.
