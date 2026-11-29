# Leukemia Classification — DCT + LBP + PCA + SVM

Acute Lymphoblastic Leukemia blood-smear images, 4 classes (Benign, Early
Pre-B, Pre-B, Pro-B). DCT + LBP features (43 dims), PCA, RBF SVM. Rebuilt
from scratch from the source Kaggle notebook — code cells only, no markdown
in the notebook. Full detail: [`REPORT.md`](REPORT.md).

> **⚠️ OVERFIT WARNING.** The source notebook is an **overfit demo** with
> `honest_mode=False`: its headline **98.16% validation accuracy** comes
> from a setup where the scaler and PCA are fit on **all 3,242 images before
> the split**, on a validation set of only **n = 163**. That number is **NOT
> a clean verified result**. The fair estimate from this reproduction is the
> honest rerun below: **97.84% validation accuracy (n = 649)**, 5-fold CV
> **0.9799 ± 0.0031**. The leak inflates the headline by only ~0.3 points
> here, but only the honest number should be quoted.

## Results — claimed vs reproduced

| Mode | Split | n | Claimed (source log) | Reproduced | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|
| A — overfit demo (source config) | train | 3,079 | 99.35% | **99.35%** | 0.9915 | 0.9933 | 0.9924 |
| A — overfit demo (source config) | validation | 163 | 98.16% | **98.16%** | 0.9769 | 0.9846 | 0.9804 |
| B — honest (no leakage, 20% val) | train | 2,593 | — | **99.34%** | 0.9916 | 0.9927 | 0.9922 |
| B — honest (no leakage, 20% val) | validation | 649 | — | **97.84%** | 0.9728 | 0.9786 | 0.9755 |

Mode A reproduces the source claim **exactly** (same best params
`C=10, gamma=scale, kernel=rbf`, same per-class report, same confusion
matrix). Mode B is the same pipeline run honestly — split first, scaler and
PCA fit on train only. Pro-B is classified perfectly in both modes; the
main errors are Early Pre-B ↔ Benign.

## Sample images (masked, all 4 classes)

![Sample grid](outputs/figures/eda07_sample_grid.png)

## Class balance

![Class balance](outputs/figures/eda05_class_balance.png)

Benign 512 (15.79%), Early Pre-B 979 (30.20%), Pre-B 955 (29.46%),
Pro-B 796 (24.55%). Malignant 2,730 (84.21%) vs Benign 512 (15.79%).

## DCT band energies per class

![DCT bands](outputs/figures/eda15_dct_bands.png)

Band energies fall with frequency in every class; Benign has the highest
DC (70.60) and total DCT energy (11,813).

## Confusion matrices

Honest mode (validation n=649, 14 errors — mostly Early Pre-B ↔ Benign):

![Confusion matrix — honest](outputs/figures/confusion_matrix_honest.png)

Overfit-demo mode (validation n=163, 3 errors — exact match to the source):

![Confusion matrix — overfit demo](outputs/figures/confusion_matrix_overfit.png)

## Dataset

Blood Cells Cancer (ALL) — 3,242 JPG blood-smear images from 89 patients
(Taleqani Hospital, Tehran; Zeiss camera, 100×; flow-cytometry ground
truth). Kaggle `mohammadamireshraghi/blood-cell-cancer-all-4class`,
**CC BY-NC 4.0**. Local copy: `data/Blood cell Cancer [ALL]/` (~1.8 GB).
3,196 images at 1024×768, 46 at 2560×1920; all 4:3. 40 files are
byte-identical duplicates (same md5) of another file in the dataset.

## How to run

```bash
cd 07-leukemia-dct-lbp-pca-svm-98
# download the dataset first if data/ is empty (~1.8 GB):
~/workspace/venv_nb/bin/kaggle datasets download \
  -d mohammadamireshraghi/blood-cell-cancer-all-4class -p data --unzip
# execute (about 19 minutes):
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  leukemia-dct-lbp-pca-svm.ipynb \
  --output leukemia-dct-lbp-pca-svm.ipynb \
  --ExecutePreprocessor.timeout=7200
```

Notebook: `leukemia-dct-lbp-pca-svm.ipynb` — **47 code cells, 0 markdown
cells, 30 EDA code cells**, executed end-to-end with 0 errors. Running it
regenerates `outputs/figures/` (22 PNGs), `outputs/tables/` (20 CSVs) and
`outputs/models/` (SVM/scaler/PCA + text reports for both modes).

## Source

Original notebook by **JOHN ANNISH COLIN J** (johnannish2005), Apache 2.0:
https://www.kaggle.com/code/johnannish2005/dct-lbp-pca-svm-leukemia/log
— the source file is kept for audit in
`../_source-archive/07-leukemia/` (not in this folder). Data paper:
Ghaderzadeh et al. 2022, *Int J Intell Syst* 37:5113–5133,
doi:10.1002/int.22753.

**Limitations in one line:** no patient IDs exist in the dataset, so both
modes split by image, not by patient — same-patient images can sit on both
sides of the split. Single centre, single camera, no external test set.
Not a medical device.
