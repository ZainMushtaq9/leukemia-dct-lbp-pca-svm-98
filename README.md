# Leukemia Classification — DCT + LBP + PCA + SVM

Classify microscopic blood-smear images into four classes — Benign, [Malignant] early Pre-B, [Malignant] Pre-B, [Malignant] Pro-B — from 39 hand-built features per image: DCT band energies, uniform LBP texture, intensity statistics, colour moments from the original RGB smear, and an Otsu cell-mask fraction.

## The honest point of this notebook

The standard pipeline for this dataset fitted its scaler and PCA on **all** images before the train/test split, so the test images shaped the transformation used to score them. This notebook splits first (80/20, stratified, seed 42) and fits the scaler and PCA on training images only. The numbers below are the honest ones, measured on 649 held-out test images the models never saw in training.

## Results (held-out test set, n = 649)

| Model | Accuracy | F1 macro | F1 weighted | Recall (Benign) |
|---|---|---|---|---|
| **SVM (RBF, tuned)** | **0.9707** | **0.9658** | **0.9708** | **0.9320** |
| Random Forest | 0.9584 | 0.9540 | 0.9586 | 0.9126 |
| Logistic Regression | 0.9445 | 0.9386 | 0.9452 | 0.9320 |

Best model: **SVM (RBF, tuned)** — C=10, gamma=scale, 3-fold cross-validated macro-F1 0.9778. Train accuracy 0.9923 vs test accuracy 0.9707 (gap +0.0216): it generalises well, with no serious overfitting.

![Model comparison — accuracy and macro-F1 on the held-out test set (n=649)](figures/model-comparison.png)

Per-class results for the SVM: Pre-B F1 0.9921, Pro-B F1 0.9938 (recall 1.0000), early Pre-B F1 0.9588, Benign F1 0.9187 — the Benign class is the weakest, most often confused with early Pre-B.

![Confusion matrix — SVM (RBF, tuned) on the held-out test set](figures/confusion-matrix-svm.png)

Final check on three held-out test images (first Benign, first early Pre-B, first Pre-B — a fixed rule, no cherry-picking): **3/3 correct**.

## Dataset

Blood Cell Cancer (ALL): 3,242 microscopic blood-smear images.

| Class | Images |
|---|---|
| Benign | 512 |
| [Malignant] early Pre-B | 979 |
| [Malignant] Pre-B | 955 |
| [Malignant] Pro-B | 796 |

Split: 2,593 training / 649 test images (stratified, seed 42).

## How it works

1. Each image is resized to 128×128, contrast-enhanced with CLAHE, and an Otsu threshold gives a cell mask.
2. 39 features per image: 17 DCT band energies, 10 uniform-LBP histogram bins, 4 intensity statistics, 7 colour moments, 1 cell-mask fraction.
3. Features were extracted once and cached in `features.csv` (3,242 × 39, 0 missing values); the notebook loads the cached file when present.
4. `StandardScaler` + `PCA` (95% variance, 11 components) fitted on training images only, then SVM / Random Forest / Logistic Regression, all with balanced class weights.

## Files

- `07-leukemia-github.ipynb` — the full executed notebook (34 code cells, 0 markdown cells, 0 comments, 0 error outputs)
- `REPORT.md` — full report: gap, innovation, methodology, results, validation, prediction demo, future plan, references, reproducibility
- `figures/confusion-matrix-svm.png` — confusion matrix of the best model on the test set
- `figures/model-comparison.png` — accuracy and macro-F1 of the three models

## Limits

One image collection from one release — the model has never seen another hospital's microscope, stain or camera. This is a modelling exercise, not a diagnostic tool.
