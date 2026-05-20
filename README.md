# Microfibre Quality Estimation

**Estimating instance segmentation quality without ground truth — a meta-learning approach with Test-Time Augmentation consistency.**

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-Detectron2-orange.svg)](https://github.com/facebookresearch/detectron2)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

When deploying a Mask-RCNN model to automatically detect microfibres in microscopy images, a key practical question arises: **can we know how well the model is performing on a given image — without having manual annotations to compare against?**

This project builds a **meta-regressor** that predicts the IoU (Intersection over Union) quality of the model's segmentation from features derived purely from the model's own outputs and the input image. No ground-truth labels are used at inference time.

The framework is evaluated on two real-world microscopy datasets and demonstrates that:
- TTA (Test-Time Augmentation) consistency is the single most informative quality signal
- A Random Forest meta-regressor combining TTA, CNN, and hand-crafted features significantly outperforms detection confidence alone
- Selective prediction (abstaining on low-confidence images) yields substantial quality gains

---

## Datasets

| Dataset | Images | GT fibres | Mean IoU | HuggingFace |
|---------|--------|-----------|----------|-------------|
| **CA** | 1,287 | 1,774 | 0.393 | [![HF](https://img.shields.io/badge/🤗-femartip%2Fmicrofibres__CA__filter-yellow)](https://huggingface.co/datasets/femartip/microfibres_CA_filter) |
| **Glass** | 1,203 | 1,369 | 0.487 | [![HF](https://img.shields.io/badge/🤗-femartip%2Fmicrofibres__Glass__filter-yellow)](https://huggingface.co/datasets/femartip/microfibres_Glass_filter) |

Microscopy images of microfibre particles on two substrate types (cellulose acetate and glass filters). Each image may contain zero or more fibre instances annotated with polygon masks.

### Sample predictions (CA dataset)

![Sample mask overlays](outputs_d2_v2/03_mask_overlay_grid.png)

*Green = ground truth, Red = Mask-RCNN prediction. Images span a range of IoU values from near-perfect to poor.*

---

## Method

```
Input image
    │
    ├─► Mask-RCNN inference ──► Hand-crafted features (shape, texture, confidence)
    │           │
    │           ├─► Multi-threshold inference ──► Stability features (mt_area_range, ...)
    │           │
    │           └─► TTA (×5 augmentations) ──► Consistency features (tta_iou_mean, ρ≈0.54)
    │
    └─► ResNet-50 backbone ──► PCA(32) ──► CNN features
                                               │
                          All features combined ▼
                        Random Forest meta-regressor
                                    │
                                    ▼
                          Predicted IoU score
```

### Feature groups

| Group | # features | Key signals |
|-------|-----------|-------------|
| Hand-crafted | ~40 | Mask area, aspect ratio, edge density, texture |
| Detection confidence | 4 | `conf_score_mean`, score variance, multi-threshold stability |
| TTA consistency | 6 | `tta_iou_mean`, pairwise mask agreement across 5 augmentations |
| CNN (PCA) | 32 | ResNet-50 FPN features compressed via fold-local PCA |

### Honest 5-fold cross-validation

To avoid any data leakage, **a separate Mask-RCNN model is trained for each fold** — predictions on the test fold always come from a model that has never seen those images during training. PCA and RobustScaler are also fit exclusively on training data within each fold.

---

## Results

### IoU prediction (5-fold CV, out-of-fold)

| Model | CA R² | CA MAE | CA ρ | Glass R² | Glass MAE | Glass ρ |
|-------|-------|--------|------|----------|-----------|---------|
| Baseline (hand-crafted only) | 0.191 | 0.138 | 0.388 | 0.297 | 0.125 | 0.486 |
| + Conf + TTA + CNN (RF) | **0.402** | **0.113** | **0.626** | **0.544** | **0.098** | **0.683** |

*ρ = Spearman rank correlation. Adding TTA and CNN features roughly doubles the R² and ρ on both datasets.*

### Feature importance (descriptive, full-data RF)

![Feature importance CA](outputs_5fold_ca/fi_improved_top30.png)

`tta_iou_mean` ranks as the most informative single feature on both datasets, followed by multi-threshold confidence signals and CNN components.

### Selective prediction (risk–coverage)

By ranking images using the meta-regressor score and accepting only the most confident fraction, mean IoU improves substantially over the global average:

![Risk-coverage curves](risk_coverage_v8.png)

| Signal | CA gain @20% | Glass gain @20% |
|--------|-------------|-----------------|
| Meta-regressor (RF) | +0.143 | +0.144 |
| TTA consistency | +0.126 | +0.105 |
| Detection confidence | lower | lower |

---

## Repository structure

```
.
├── train_5fold_mrcnn.py          # Train 5 fold-specific Mask-RCNN models
├── train_2fold_mrcnn.py          # 2-fold version (earlier experiment)
├── extract_improved_features.py  # TTA + multi-threshold + CNN feature extraction
├── feature_importance_improved.py# Descriptive feature importance analysis
├── run_cv_evaluation.py          # 5-fold CV evaluation of meta-regressors
├── glass_pipeline.py             # End-to-end pipeline for Glass dataset
├── ablation_calibration.py       # Ablation: temperature scaling
├── ablation_confidence_split.py  # Ablation: high/low confidence split
├── ablation_noconf.py            # Ablation: removing confidence features
├── microfibre_iou_metalearning_detectron2_v2_report.pdf  # Full technical report
│
├── CA_final_model/               # Fold model configs + COCO inference results
├── Glass_final_model/            # Fold model configs + COCO inference results
│
├── outputs_5fold_ca/             # CA results: figures, CSVs
│   ├── results_5fold_cv.csv      # Baseline CV results
│   ├── results_improved_cv.csv   # Improved (TTA+CNN) CV results
│   ├── improved_results.png      # Model comparison plot
│   ├── fi_improved_top30.png     # Top-30 feature importances
│   └── fi_improved_correlation.png
│
├── outputs_5fold_glass/          # Glass results (same structure)
│
├── outputs_d2_v2/                # Exploratory figures and ablations
│
└── risk_coverage_v8.png          # Selective prediction figure (both datasets)
```

---

## Requirements

```
detectron2
torch
scikit-learn
xgboost
pandas
numpy
matplotlib
scipy
joblib
datasets  # HuggingFace
```

The models were trained on a GPU cluster using Detectron2 with a ResNet-50-FPN backbone pretrained on COCO.

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{palomino2026microfibre,
  title     = {Estimating Microfibre Segmentation Quality Without Ground Truth:
               A Meta-Feature Approach with Test-Time Augmentation Consistency},
  author    = {Palomino-Medina, Cesar},
  booktitle = {Workshop on Uncertainty and Robustness in Machine Learning (STAI),
               ECML PKDD 2026},
  year      = {2026},
  publisher = {Springer LNCS}
}
```

---

## Technical report

A full technical report (12 sections, including ablations, calibration analysis, and per-fold breakdowns) is available at [`microfibre_iou_metalearning_detectron2_v2_report.pdf`](microfibre_iou_metalearning_detectron2_v2_report.pdf).
