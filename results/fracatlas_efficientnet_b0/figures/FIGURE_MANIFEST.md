# Figure manifest

Generated from executed results. Insert each figure at the stated location.

| File | Paper location | Source data |
|---|---|---|
| `fig1_patient_flow.png` | Section 4.1, after the first paragraph | class_balance in *_training.json |
| `fig2_dataset_distribution.png` | Section 4.1, beside Table I | class_balance in *_training.json |
| `fig3_training_curves.png` | Section 4.2 | history in *_training.json |
| `audit_near_duplicate_pairs.png` | unassigned |  |
| `fig4_confusion_matrix.png` | Section 4.3, after Table II | predictions/all.csv |
| `fig5_roc_curves.png` | Section 4.4, after Table III | predictions/all.csv |
| `fig6_pr_curves.png` | Section 4.4, after Fig. 5 | predictions/all.csv |
| `fig7_model_comparison.png` | Section 4.4, after Fig. 6 | all_models.json |
| `fig8_gradcam_examples.png` | Section 4.7 | checkpoint + predictions/all.csv |
| `fig9_inference_time.png` | Section 4.8 | inference_timing.json |

## Captions

**fig1_patient_flow.png**

> Fig. 1. Flow of images from the public release through partitioning to analysis, with counts included and excluded at each step.

**fig2_dataset_distribution.png**

> Fig. 2. Class distribution across the training, validation and test partitions.

**fig3_training_curves.png**

> Fig. 3. Training and validation loss, and validation ROC-AUC per epoch. The dashed line marks the checkpoint retained.

**fig4_confusion_matrix.png**

> Fig. 4. Confusion matrix on the internal test partition at the validation-selected operating threshold.

**fig5_roc_curves.png**

> Fig. 5. Receiver operating characteristic curves for all models on the internal test partition.

**fig6_pr_curves.png**

> Fig. 6. Precision-recall curves with the class prevalence marked. Average precision is the more informative summary under class imbalance.

**fig7_model_comparison.png**

> Fig. 7. ROC-AUC by model with 95% bootstrap confidence intervals.

**fig8_gradcam_examples.png**

> Fig. 8. Grad-CAM saliency for representative test cases: the most confident true positive and true negative, and the most confident false positive and least confident false negative.

**fig9_inference_time.png**

> Fig. 9. Single-image inference latency by architecture, measured after warm-up on the stated hardware.
