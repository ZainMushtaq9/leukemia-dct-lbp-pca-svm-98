# Leukemia Classification — DCT + LBP + PCA + SVM (Acute Lymphoblastic Leukemia)

## Complete Report — Repo 07 of the GitHub 200-Notebooks Project

**Notebook:** `leukemia-dct-lbp-pca-svm.ipynb` (47 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 29 November 2026
**Seed used everywhere:** 42

**No-markdown rebuild (29 November 2026, user rule):** the notebook contains
**0 markdown cells — code cells only**. All 30 EDA cells are code cells with a
short `# EDA N` comment header and real printed/chart output; there are no
markdown headings and no long explanation comments in the notebook. All
explanation, graphs and tables live in this report and in `README.md`.

**What this rebuild is:** a from-scratch rebuild of the source Kaggle notebook
(variables renamed consistently, own code structure), running the source
pipeline exactly — DCT + LBP + PCA + SVM, seed 42 — on the full 3,242-image
dataset. Nothing in the training pipeline was changed. One addition: the
source's leaked "overfit demo" configuration is run exactly as the source
runs it (**Mode A**) and then the same pipeline is re-run the honest way —
split first, scaler and PCA fit on the training set only (**Mode B**) — so the
report can show what the leak actually costs.

> **⚠️ OVERFIT WARNING — READ FIRST.** The source notebook says it is an
> **overfit demo** and that `honest_mode=False` biases results toward
> overfitting. Its headline number — **98.16% validation accuracy** — comes
> from Mode A, where the scaler and PCA are fit on **all 3,242 images before
> the split**, and the validation set is only **n = 163** (5%). That number is
> **NOT a clean verified result**. The fair estimate from this reproduction is
> **Mode B (honest): 97.84% validation accuracy on n = 649** (20% split, no
> leakage), with 5-fold CV accuracy **0.9799 ± 0.0031** on the honest training
> set. The two numbers are close (the leak inflates the headline by only
> ~0.3 percentage points here), but only Mode B should be quoted as the
> verified result — and even Mode B splits by **image, not by patient**
> (see Limitations, §8), so it may still be optimistic.

---

## 1. Source

| Item | Detail |
|---|---|
| Source notebook | https://www.kaggle.com/code/johnannish2005/dct-lbp-pca-svm-leukemia/log |
| Source file (audit only, not in this folder) | Moved to `../_source-archive/07-leukemia/dct-lbp-pca-svm-leukemia.ipynb` (11,650 bytes, 1 code cell, as downloaded) |
| Author | JOHN ANNISH COLIN J (Kaggle username `johnannish2005`) |
| Published | 2025-11-06 |
| License | Apache 2.0 (shown on the Kaggle notebook page) |
| Dataset used by the source | Acute Lymphoblastic Leukemia image dataset (Kaggle dataset id 8328502, slug `acute-lymphoblastic-leukemia`) |
| Models in the source | DCT + LBP feature extraction, PCA, SVM (RBF) with GridSearchCV |

**Attribution:** This repo is a reproduction of the Kaggle notebook above.
The original work is by JOHN ANNISH COLIN J, licensed under Apache 2.0.
The new notebook, the 30-cell EDA, the honest-mode rerun, the validation
tables and this report are new work built on it. The source notebook is kept
unchanged in `_source-archive/07-leukemia/` for audit only; it is not part of
this repo folder.

**What the source code does (single code cell, config as written):**

- **Config:** `IMG_SIZE=256`, `USE_CLAHE=True`, `USE_OTSU_MASK=True`,
  `honest_mode=False`, `use_pca=True`, `leakage_in_overfit=True`,
  `VAL_SIZE_HONEST=0.2`, `VAL_SIZE_OVERFIT=0.05`, `RANDOM_STATE=42`.
- **Preprocessing:** load each image in grayscale → CLAHE (clip limit 2.0,
  8×8 tiles) → Otsu threshold mask (inverted if the threshold mean is above
  127) → resize to 256×256.
- **Features (43 per image):** DCT on the 64×64 top-left corner in zigzag
  order — the DC coefficient plus 16 log10 band energies over the first 2,048
  AC coefficients, plus mean / std / energy / kurtosis-like statistic
  (21 dims); uniform LBP with P=16, R=2.0 → 18-bin histogram (18 dims);
  intensity statistics mean / std / max / min (4 dims).
- **Mode A (overfit demo, the source default):** StandardScaler and PCA
  (`n_components=0.999`) fit on **all** images, then a 5% stratified split,
  then GridSearchCV (5 folds × 16 candidates = 80 fits) over C [10, 50, 100,
  500], gamma [scale, 0.1, 0.05, 0.01], kernel rbf, class weights balanced.
- **Mode B (honest, in the source code but switched off):** 20% split first,
  scaler and PCA (`n_components=0.99`) fit on the training set only, then
  GridSearchCV over C [0.5, 1, 10], gamma [scale, 0.01, 0.001], kernel rbf.
- **Artifacts saved by the source:** `svm_overfit_demo.joblib`,
  `scaler_overfit_demo.joblib`, `pca_overfit_demo.joblib`,
  `overfit_report.txt`.
- **The source log's own warning:** "NOTE: If honest_mode=False, results are
  biased toward overfitting. Switch honest_mode=True for fair evaluation."

**What the source log reports (from the Kaggle log page):** 3,242 images
loaded; feature matrix (3,242, 43); GridSearchCV 5 folds × 16 candidates =
80 fits; best params `{'C': 10, 'gamma': 'scale', 'kernel': 'rbf'}`;
**Training Accuracy 99.35%**; **Validation Accuracy 98.16%** (validation
n=163; support Benign 26, Early Pre-B 49, Pre-B 48, Pro-B 40); confusion
matrix `[[26,0,0,0],[2,47,0,0],[0,1,47,0],[0,0,0,40]]`. The source ran
174.6 s on a Kaggle GPU P100.

**Dataset identification — the 3,242-image version matters.** The source
kernel's attached dataset (id 8328502, slug `acute-lymphoblastic-leukemia`)
could not be resolved to an owner through the Kaggle API, so it cannot be
downloaded directly by slug. Two candidate copies were checked:

- `mehradaria/leukemia` (115 MB, ODbL-1.0): 3,256 images — Benign 504,
  Early Pre-B 985, Pre-B 963, Pro-B 804. **Rejected:** its counts do not
  match the source (3,242 loaded), and its Benign count of 504 cannot produce
  the source's validation support of 26 (5% of 504 → 25; 5% of 512 → 26).
- `mohammadamireshraghi/blood-cell-cancer-all-4class` (1,807,890,919 bytes,
  CC BY-NC 4.0): **Benign 512, Early Pre-B 979, Pre-B 955, Pro-B 796 =
  3,242 — an exact match** to the source, including the validation-support
  proof above. This is the dataset used in this repo. It is the same
  3,242-image release described in the literature (see §2).

---

## 2. Dataset

| Item | Detail |
|---|---|
| Dataset | Blood Cells Cancer (ALL) — Acute Lymphoblastic Leukemia microscopic blood-smear images |
| Kaggle slug used | `mohammadamireshraghi/blood-cell-cancer-all-4class` |
| License | CC BY-NC 4.0 |
| Local copy in this repo | `data/Blood cell Cancer [ALL]/` (~1.8 GB, 3,242 JPG images in 4 class folders) |
| Images | **3,242** |
| Classes (4) | Benign **512 (15.79%)**; Early Pre-B **979 (30.20%)**; Pre-B **955 (29.46%)**; Pro-B **796 (24.55%)** |
| Binary split | Malignant 2,730 (84.21%) vs Benign 512 (15.79%) |
| Original sizes | 3,196 images at 1024×768; 46 images at 2560×1920 (the 46 large images are in Benign and Pro-B only) |
| Aspect ratio | 4:3 for every image |
| File format | JPG only (all 3,242 files) |
| Class folders on disk | `Benign`, `[Malignant] early Pre-B`, `[Malignant] Pre-B`, `[Malignant] Pro-B` |

**Origin (published literature).** The 3,242-image release comes from 89
patients at Taleqani Hospital, Tehran; images were taken with a Zeiss camera
at 100× magnification as JPGs, with ground truth from flow cytometry.
Ghaderzadeh et al. 2022, *International Journal of Intelligent Systems*
37:5113–5133, doi:10.1002/int.22753. Dataset DOI:
10.34740/KAGGLE/DSV/2175623.

**File sizes.** Mean file size per class: Benign 705.5 KB (std 652.6, max
3,053.9 — the large 2560×1920 images), Early Pre-B 521.8 KB (std 21.5),
Pre-B 532.3 KB (std 22.4), Pro-B 483.9 KB (std 218.0, max 2,806.0). The two
malignant classes with only 1024×768 images are tightly clustered in size;
Benign and Pro-B vary widely because they contain the 46 large images.

**Duplicates.** EDA 20 found **40 files whose md5 hash is duplicated**
elsewhere in the dataset — i.e. 40 files are byte-identical copies of another
file in the collection. They were kept (the source keeps them too); see
Limitations §8.

**Splits used in this repo (seed 42, stratified):** Mode A — train 3,079 /
validation 163 (5%). Mode B — train 2,593 / validation 649 (20%).

---

## 3. EDA summary — 30 cells

The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `# EDA N` comment header. Every cell produces a real
output (table or chart). All EDA cells work on copies of the data
(`eda_inv`, `eda_imgs`, `eda_labels`), so they cannot change the training
data or the results. Sample images are drawn with the fixed seed 42.

| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Inventory shape, columns, dtypes | Shape, columns, dtypes | (3,242, 6): file, filename, label, orig_height, orig_width, file_kb; Early Pre-B 979, Pre-B 955, Pro-B 796, Benign 512 |
| 2 | First 10 inventory rows | `head(10)` | First rows are Benign `Sap_013 (1).jpg` … `(18).jpg`, 768×1024, 340–550 KB |
| 3 | Last 10 inventory rows | `tail(10)` | Last rows are Pro-B `Snap_757.jpg` … `Snap_768.jpg`, 768×1024, 448–484 KB |
| 4 | File extensions | Extension counts | **jpg only — all 3,242 files** |
| 5 | Class counts and % + bar chart | Counts, % | Benign 512 (15.79%), Early Pre-B 979 (30.20%), Pre-B 955 (29.46%), Pro-B 796 (24.55%) |
| 6 | Benign vs malignant | Binary counts + chart | Malignant 2,730 (84.21%) vs Benign 512 (15.79%) — heavily imbalanced toward malignant |
| 7 | Sample image grid 4×4 | Masked sample images, all classes | Real blood-smear fields; cells visible after Otsu masking |
| 8 | Original image dimensions | Height × width counts | 3,196 at 768×1024; 46 at 1920×2560 |
| 9 | Size stats per class | Min/max/mean height and width | Benign height mean 855.75 (768–1920); Early Pre-B and Pre-B all 768; Pro-B mean 778.13 |
| 10 | File size (KB) per class + boxplot | Mean/std/min/max per class | Benign mean 705.5 KB (std 652.6, max 3,053.9); Early Pre-B 521.8 (std 21.5); Pre-B 532.3 (std 22.4); Pro-B 483.9 (std 218.0, max 2,806.0) |
| 11 | Mean intensity per class (50/class) | Bar chart | Benign 71.65, Early Pre-B 57.18, Pre-B 57.81, Pro-B 54.60 — Benign is brightest |
| 12 | Intensity histograms (50/class) | 4 histograms | Background peak at 0 dominates; malignant classes peak lower |
| 13 | CLAHE before/after | Side-by-side images | CLAHE visibly lifts cell contrast against the background |
| 14 | Otsu mask + coverage (20/class) | Mask images, coverage mean ± std | Benign 0.269 ± 0.185, Early Pre-B 0.431 ± 0.036, Pre-B 0.435 ± 0.082, Pro-B 0.349 ± 0.034 — Benign masks vary most |
| 15 | DCT band energies (20/class) | DC + 16 band means | DC: Benign 70.60, Early Pre-B 56.82, Pre-B 61.02, Pro-B 55.79; band energies fall with frequency in every class; total DCT energy Benign 11,813 vs Early Pre-B 6,894, Pre-B 8,850, Pro-B 7,370 |
| 16 | LBP histograms (20/class) | 18-bin uniform-LBP histograms | One bin (lbp_16) dominates every class (~0.55 of the mass) |
| 17 | Intensity stats table (50/class) | Mean-of-mean/std/max/min | Mean-of-mean: Benign 68.60, Early Pre-B 58.27, Pre-B 68.51, Pro-B 55.39; mean-of-max 204.2 / 183.0 / 197.8 / 196.0; mean-of-min 0.0 in all classes |
| 18 | Mean image per class | 4 mean images | Class means show the same smear layout with different brightness |
| 19 | Std image per class | 4 std images | Variation concentrates where cells sit, not in the background |
| 20 | Duplicates | Filename, size and md5 duplicates | **40 files share an md5 hash with another file** — byte-identical duplicates exist in the dataset |
| 21 | Benign sample grid | 8 Benign images | Benign fields look sparser, with more empty background |
| 22 | Early Pre-B sample grid | 8 Early Pre-B images | Dense cellular fields |
| 23 | Pre-B sample grid | 8 Pre-B images | Dense cellular fields |
| 24 | Pro-B sample grid | 8 Pro-B images | Dense cellular fields |
| 25 | Aspect ratio | Width/height per class | **1.3333 (4:3) for every image, every class** |
| 26 | RGB channel means (20 colour images/class) | R/G/B means | Benign R 221.4 G 216.7 B 236.3; Early Pre-B R 198.6 G 210.8 B 238.7; Pre-B R 214.7 G 221.8 B 243.6; Pro-B R 236.7 G 241.3 B 233.7 — blue channel highest in three classes, red highest in Pro-B |
| 27 | Intensity percentiles (50/class) | p5/p25/p50/p75/p95 | p5/p25/p50 are 0.0 in every class (background-dominated); p75: Benign 152, Early Pre-B 125, Pre-B 120, Pro-B 132; p95: 247 / 162 / 238 / 177 |
| 28 | DCT DC boxplot (20/class) | DC distribution | Benign DC is highest and most spread; Pro-B lowest |
| 29 | Uniform-LBP share (20/class) | Mean ± std | Benign 0.343 ± 0.068, Early Pre-B 0.319 ± 0.022, Pre-B 0.344 ± 0.083, Pro-B 0.281 ± 0.035 — Pro-B has the least uniform texture |
| 30 | EDA summary table | Totals, classes, features, split sizes, duplicates | 3,242 images, 4 classes, 43 features per image, 40 duplicated-md5 files (the table's split-size rows are floor arithmetic; the actual stratified splits are 163 and 649) |

**Main EDA conclusions:** the classes are imbalanced (Benign is only 15.8%
of the data, and malignant is 84.2%); Benign images are brighter (mean
intensity 71.65 vs 54.60–57.81) and have lower Otsu coverage with much higher
variance (0.269 ± 0.185), which is consistent with sparser fields and more
empty background; the 46 large 2560×1920 images sit only in Benign and Pro-B
and drive the file-size variance in those classes; every image is 4:3 JPG;
40 files are byte-identical duplicates of another file; and the dominant
uniform-LBP bin carries ~55% of the texture mass in every class, so texture
differences between classes are subtle — most of the signal in the 43
features comes from the DCT bands and the intensity statistics.

---

## 4. Models

The pipeline is the source's pipeline, rebuilt from scratch with renamed
variables. Every image is loaded in grayscale, enhanced with CLAHE
(clip limit 2.0, 8×8 tiles), masked with an Otsu threshold (inverted when the
threshold mean is above 127), and resized to 256×256. Features are extracted
per image (43 dims) and the classifier is an RBF support-vector machine with
balanced class weights, tuned by 5-fold GridSearchCV. Seed 42 everywhere.

| Feature group | How it is built | Dims |
|---|---|---|
| DCT | `cv2.dct` on the 64×64 top-left corner, zigzag order; DC coefficient + 16 log10 band energies over the first 2,048 AC coefficients + mean / std / energy / kurtosis-like statistic | 21 |
| LBP | `skimage` uniform local binary pattern, P=16, R=2.0 → 18-bin histogram | 18 |
| Intensity | Mean / std / max / min of the resized grayscale image | 4 |
| **Total** | | **43** |

Feature checks: **NaN count 0, inf count 0**; feature range 0.000–26,613.824
(the max is the DCT energy). Feature means: DCT DC 61.57 ± 19.36, DCT energy
8,869.35 ± 5,737.64, dominant LBP bin (lbp_16) 0.555 ± 0.065, intensity mean
61.33 ± 19.28, intensity std 71.04 ± 17.18, intensity max 193.60 ± 26.68.
Full table: `outputs/tables/feature_summary.csv`.

| Mode | What it does | PCA | Split (seed 42, stratified) | Grid (5-fold, RBF, balanced weights) | Best params | Best CV score (train folds) |
|---|---|---|---|---|---|---|
| **A — overfit demo (source config)** | Scaler + PCA fit on **all 3,242 images**, then split | 0.999 → **31 components** (variance kept 0.9992) | train 3,079 / val 163 (5%) | C [10, 50, 100, 500], gamma [scale, 0.1, 0.05, 0.01] — 80 fits | **C=10, gamma=scale, kernel=rbf** | 0.9818 |
| **B — honest** | Split **first**, scaler + PCA fit on train only | 0.99 → **20 components** | train 2,593 / val 649 (20%) | C [0.5, 1, 10], gamma [scale, 0.01, 0.001] — 45 fits | **C=10, gamma=scale, kernel=rbf** | 0.9811 |

Both modes pick the same best hyperparameters. Class weights (balanced):
Mode A — Benign 1.583, Early Pre-B 0.8279, Pre-B 0.8487, Pro-B 1.0182;
Mode B — Benign 1.585, Early Pre-B 0.8279, Pre-B 0.8485, Pro-B 1.0177.

---

## 5. Results — claimed vs reproduced

> **⚠️ OVERFIT CAVEAT (top of Results, as required).** The source notebook
> is an overfit demo with `honest_mode=False`: in Mode A the scaler and PCA
> see all 3,242 images before the split, and the validation set is only
> n = 163. **Do not present the 98.16% validation accuracy as a clean
> verified result.** The fair number from this reproduction is **Mode B
> (honest): 97.84% validation accuracy, n = 649**, with 5-fold CV
> 0.9799 ± 0.0031.

| Mode | Split | n | Claimed accuracy (source log) | Reproduced accuracy (this run) | Reproduced precision (macro) | Reproduced recall (macro) | Reproduced F1 (macro) |
|---|---|---|---|---|---|---|---|
| A — overfit demo (source config) | train | 3,079 | 99.35% | **99.35%** (0.9935) | 0.9915 | 0.9933 | 0.9924 |
| A — overfit demo (source config) | validation | 163 | 98.16% | **98.16%** (0.9816) | 0.9769 | 0.9846 | 0.9804 |
| B — honest (no leakage, 20% val) | train | 2,593 | — (not run by the source) | **99.34%** (0.9934) | 0.9916 | 0.9927 | 0.9922 |
| B — honest (no leakage, 20% val) | validation | 649 | — (not run by the source) | **97.84%** (0.9784) | 0.9728 | 0.9786 | 0.9755 |

Full table: `outputs/tables/model_comparison.csv`.

**What this means:** Mode A reproduces the source claim **exactly** — train
99.35% and validation 98.16%, the same best hyperparameters (C=10,
gamma=scale, rbf), the same per-class report and the same confusion matrix
(see §6). That is a clean, bit-for-bit reproduction of the source's numbers,
not a coincidence: the same dataset (verified by the 3,242 count and the
Benign validation support of 26), the same seed, the same grid.

The honest rerun then shows what the leak actually costs: **almost
nothing on this pipeline**. Mode B validation is 97.84% vs Mode A's 98.16%
— a gap of 0.32 percentage points — and Mode B is measured on a validation
set four times larger (649 vs 163), so it is the more reliable estimate.
The reason the leak is mild here is that the features are computed
per-image; fitting the scaler and PCA on all images leaks only global
statistics, not labels or images across the split. The "overfit demo" label
is still correct as a description of the *design* (leakage + tiny validation
set), and the headline must still not be quoted as clean — but the honest
number is barely lower, which is itself a useful finding: this pipeline's
accuracy is not an artefact of the leak. The remaining optimism is the
patient-level split problem in §8, which affects both modes equally.

**Per-class validation results**

Mode A (validation n=163):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Benign | 0.93 | 1.00 | 0.96 | 26 |
| Early Pre-B | 0.98 | 0.96 | 0.97 | 49 |
| Pre-B | 1.00 | 0.98 | 0.99 | 48 |
| Pro-B | 1.00 | 1.00 | 1.00 | 40 |

Mode B honest (validation n=649):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Benign | 0.92 | 0.97 | 0.94 | 103 |
| Early Pre-B | 0.98 | 0.95 | 0.97 | 196 |
| Pre-B | 0.99 | 0.99 | 0.99 | 191 |
| Pro-B | 1.00 | 1.00 | 1.00 | 159 |

Pro-B is classified perfectly in both modes (40/40 and 159/159). Benign has
the lowest precision in both modes (0.93 / 0.92): the model sometimes calls
Early Pre-B images Benign, and vice versa. Full tables:
`outputs/tables/classification_report_overfit.csv`,
`outputs/tables/classification_report_honest.csv`.

---

## 6. Model validation

### 6.1 5-fold cross-validation (honest training set, n=2,593)

StratifiedKFold, 5 splits, shuffle, seed 42, best honest estimator.
Full table: `outputs/tables/cv_table.csv`.

| Fold | CV accuracy | CV F1 (macro) |
|---|---|---|
| 1 | 0.9846 | 0.9822 |
| 2 | 0.9788 | 0.9743 |
| 3 | 0.9769 | 0.9746 |
| 4 | 0.9768 | 0.9731 |
| 5 | 0.9826 | 0.9804 |
| **Mean ± std** | **0.9799 ± 0.0031** | **0.9769 ± 0.0036** |

**Reading:** the cross-validated accuracy (0.9799) agrees with the honest
hold-out validation (0.9784) to within 0.15 points, and the fold-to-fold
spread is small (±0.0031). The honest result is stable, not a lucky split.

### 6.2 Confusion matrices (rows = true, columns = predicted)

Mode A — overfit demo (validation n=163; 3 errors):

|  | Benign | Early Pre-B | Pre-B | Pro-B |
|---|---|---|---|---|
| **Benign** | **26** | 0 | 0 | 0 |
| **Early Pre-B** | 2 | **47** | 0 | 0 |
| **Pre-B** | 0 | 1 | **47** | 0 |
| **Pro-B** | 0 | 0 | 0 | **40** |

Mode B — honest (validation n=649; 14 errors):

|  | Benign | Early Pre-B | Pre-B | Pro-B |
|---|---|---|---|---|
| **Benign** | **100** | 3 | 0 | 0 |
| **Early Pre-B** | 8 | **187** | 1 | 0 |
| **Pre-B** | 1 | 1 | **189** | 0 |
| **Pro-B** | 0 | 0 | 0 | **159** |

Charts: `outputs/figures/confusion_matrix_overfit.png`,
`outputs/figures/confusion_matrix_honest.png`.

**Error pattern:** the dominant confusion in both modes is **Early Pre-B ↔
Benign** (Mode A: 2 of 3 errors; Mode B: 11 of 14 errors). No image is ever
confused with Pro-B, and Pro-B is never missed. The Early Pre-B / Benign
boundary is the weak point — consistent with the EDA finding that Benign
images are brighter and sparser, while Early Pre-B fields are dense: the
model leans on brightness/texture, which overlaps between these two classes.

### 6.3 What was not validated

- No ROC-AUC or per-class ROC curves: the source does not compute them and
  the SVM was used with hard predictions for the comparison tables (the
  estimators were fit with `probability=True`, so probabilities exist in the
  saved models, but no AUC is reported here).
- No patient-level split (no patient IDs exist in the dataset — see §8).
- No external test set: all results are on held-out images from the same
  single-centre collection.

---

## 7. Graphs and tables

All files are generated by running the notebook. Figures are PNG; tables are
CSV.

### Figures — `outputs/figures/` (22 files)

| File | Content |
|---|---|
| `eda05_class_balance.png` | Class counts bar chart (512 / 979 / 955 / 796) |
| `eda06_binary_counts.png` | Benign vs malignant counts (512 vs 2,730) |
| `eda07_sample_grid.png` | 4×4 masked sample images, all classes |
| `eda10_filekb_boxplot.png` | File size (KB) boxplot per class |
| `eda11_intensity_by_class.png` | Mean intensity bar chart per class |
| `eda12_intensity_histograms.png` | Intensity histograms per class |
| `eda13_clahe_before_after.png` | CLAHE before/after comparison |
| `eda14_otsu_mask.png` | Otsu mask examples + coverage |
| `eda15_dct_bands.png` | DCT band-energy curves per class |
| `eda16_lbp_histograms.png` | Uniform-LBP histograms per class |
| `eda18_mean_images.png` | Mean image per class |
| `eda19_std_images.png` | Std image per class |
| `eda21_benign_grid.png` | 8 Benign sample images |
| `eda22_early_preb_grid.png` | 8 Early Pre-B sample images |
| `eda23_preb_grid.png` | 8 Pre-B sample images |
| `eda24_prob_grid.png` | 8 Pro-B sample images |
| `eda25_aspect_ratio.png` | Aspect-ratio distribution (all 4:3) |
| `eda26_rgb_channels.png` | RGB channel means per class |
| `eda28_dct_dc_boxplot.png` | DCT DC boxplot per class |
| `eda29_lbp_uniform_share.png` | Uniform-LBP share per class |
| `confusion_matrix_overfit.png` | Mode A confusion matrix (val n=163) |
| `confusion_matrix_honest.png` | Mode B confusion matrix (val n=649) |

### Tables — `outputs/tables/` (20 files)

| File | Content |
|---|---|
| `eda05_class_counts.csv` | Class counts and percentages |
| `eda06_binary_counts.csv` | Benign vs malignant counts and percentages |
| `eda08_image_dimensions.csv` | Original height × width counts (3,196 at 768×1024; 46 at 1920×2560) |
| `eda09_size_by_class.csv` | Min/max/mean height and width per class |
| `eda10_filekb_by_class.csv` | File-size (KB) descriptive statistics per class |
| `eda11_intensity_by_class.csv` | Mean intensity statistics per class (50 images/class) |
| `eda14_otsu_coverage.csv` | Otsu mask coverage mean ± std per class (20 images/class) |
| `eda15_dct_by_class.csv` | DCT DC + 16 band energies + mean/std/energy/kurtosis per class |
| `eda17_intensity_stats.csv` | Intensity mean/std/max/min per class (50 images/class) |
| `eda25_aspect_ratio.csv` | Aspect ratios per class |
| `eda26_rgb_channel_means.csv` | R/G/B channel means per class |
| `eda27_intensity_percentiles.csv` | Intensity p5/p25/p50/p75/p95 per class |
| `eda29_lbp_uniform_share.csv` | Uniform-LBP share mean ± std per class |
| `eda30_summary.csv` | EDA summary (totals, classes, features, duplicates) |
| `feature_matrix.csv` | The 43-feature matrix (3,242 rows) used for training |
| `feature_summary.csv` | Per-feature mean/std/min/max over all 3,242 images |
| `model_comparison.csv` | Train vs validation accuracy, precision, recall, F1 — both modes |
| `cv_table.csv` | 5-fold CV accuracy and F1 (macro) on the honest training set |
| `classification_report_overfit.csv` | Per-class precision/recall/F1, Mode A validation (n=163) |
| `classification_report_honest.csv` | Per-class precision/recall/F1, Mode B validation (n=649) |

### Models — `outputs/models/` (8 files)

| File | Content |
|---|---|
| `svm_overfit_demo.joblib` | Mode A SVM (C=10, gamma=scale, rbf) |
| `scaler_overfit_demo.joblib` | Mode A StandardScaler (fit on all images) |
| `pca_overfit_demo.joblib` | Mode A PCA, 31 components (fit on all images) |
| `svm_honest.joblib` | Mode B SVM (C=10, gamma=scale, rbf) |
| `scaler_honest.joblib` | Mode B StandardScaler (fit on train only) |
| `pca_honest.joblib` | Mode B PCA, 20 components (fit on train only) |
| `overfit_report.txt` | Mode A text report (best params, train/val accuracy, classification report, confusion matrix) |
| `honest_report.txt` | Mode B text report (same contents, honest mode) |

### Other files in this folder

| File | Content |
|---|---|
| `leukemia-dct-lbp-pca-svm.ipynb` | **The new notebook** — 47 code cells, 0 markdown cells, executed, no errors |
| `dct-lbp-pca-svm-leukemia.ipynb` | **Not in this folder** — the original Kaggle notebook was moved to `../_source-archive/07-leukemia/` for audit only |
| `data/Blood cell Cancer [ALL]/` | The dataset (3,242 JPG images, ~1.8 GB, 4 class folders) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |

---

## 8. Limitations

1. **The source is an overfit demo.** Mode A's 98.16% is measured with
   scaler/PCA leakage and a 163-image validation set. It is reproduced
   exactly here, but it must not be quoted as a clean result. Mode B
   (97.84%, n=649, CV 0.9799 ± 0.0031) is the verified number.
2. **No patient-level split is possible.** The 3,242 images come from 89
   patients, but the dataset carries no patient IDs. Both modes split by
   image, so images from the same patient can appear in both the training
   and validation sets. This is the main remaining source of optimism, and
   it affects Mode B too — the honest 97.84% is honest about scaler/PCA
   leakage, not about patient leakage.
3. **Single centre, single camera.** All images are from one hospital
   (Taleqani, Tehran) and one Zeiss camera at 100×. Results do not
   generalise to other labs, stains, microscopes or patient populations
   without re-validation.
4. **Duplicate images.** 40 files are byte-identical duplicates (same md5)
   of another file in the dataset. If a duplicated pair lands on opposite
   sides of the split, the validation score is inflated. They were kept
   because the source keeps them; a stricter rerun would deduplicate first.
5. **Class imbalance.** Benign is 15.8% of the data; malignant is 84.2%.
   Balanced class weights were used, but Benign precision is still the
   lowest (0.92–0.93) and the Early Pre-B ↔ Benign boundary is where almost
   all errors sit.
6. **Handcrafted features only.** DCT + LBP + intensity statistics are a
   43-dimensional summary of each image. No comparison with a CNN or
   another learned representation is made here; the source does not make
   one either.
7. **No external test set, no ROC-AUC.** All results are hold-outs from the
   same collection; no separate hospital or population was used to check
   the model, and no AUC is reported.
8. **Not a medical device.** This is a learning / portfolio notebook. It
   must not be used to diagnose leukaemia or to make treatment decisions.
9. **Dataset identification caveat.** The source kernel's attached dataset
   (id 8328502) could not be resolved to an owner through the Kaggle API,
   so the reproduction uses the `mohammadamireshraghi` copy of the same
   3,242-image release. The match is established by the exact class counts
   (512 / 979 / 955 / 796) and by the validation-support proof in §1
   (Benign support 26 ⇒ Benign count 512, not 504).

---

## 9. How to run

```bash
# 1. Go to this folder
cd 07-leukemia-dct-lbp-pca-svm-98

# 2. Download the dataset (about 1.8 GB) if data/ is empty
~/workspace/venv_nb/bin/kaggle datasets download \
  -d mohammadamireshraghi/blood-cell-cancer-all-4class -p data --unzip

# 3. Use the project Python environment
#    (scikit-learn, pandas, scipy, scikit-image, opencv, matplotlib, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
  leukemia-dct-lbp-pca-svm.ipynb \
  --output leukemia-dct-lbp-pca-svm.ipynb \
  --ExecutePreprocessor.timeout=7200
```

The notebook expects `data/Blood cell Cancer [ALL]/` with the four class
folders (`Benign`, `[Malignant] early Pre-B`, `[Malignant] Pre-B`,
`[Malignant] Pro-B`). Note the folder name contains brackets: the loader
uses `os.listdir` and escaped glob patterns, because an unescaped glob
treats `[ALL]` as a character class and matches nothing. Running the
notebook regenerates all files under `outputs/figures/`, `outputs/tables/`
and `outputs/models/`. Runtime for the verified run was **19 minutes**
(29 Nov 2026, 16:49–17:08 UTC) — most of it is loading the 3,242 large
images and extracting DCT+LBP features; the two GridSearchCV runs take
about 2 minutes combined.

Environment used for the verified run: Python 3.12.3; numpy 2.5.5;
scikit-learn 1.9.1; pandas 3.1.1; scipy 1.18.1; scikit-image 0.26.0;
opencv-python-headless 5.1.0; Pillow 13.0.0; matplotlib 3.11.2.

**Run history (for reproducibility):** the first execution attempt failed
at EDA 28 — matplotlib 3.11 removed the `labels` keyword from
`Axes.boxplot` (renamed `tick_labels`); the cell was fixed and the notebook
rebuilt. The second attempt was interrupted at 16:48 UTC by a VM restart,
after EDA and feature extraction had completed; the final run above is a
complete clean re-execution from the start (exit code 0, 47 cells, 0 errors).

---

## 10. License / attribution

- **Source notebook** (JOHN ANNISH COLIN J / johnannish2005, Kaggle,
  published 2025-11-06): Apache License 2.0. Source:
  https://www.kaggle.com/code/johnannish2005/dct-lbp-pca-svm-leukemia/log
- **Dataset:** Blood Cells Cancer (ALL), Kaggle
  `mohammadamireshraghi/blood-cell-cancer-all-4class`, **CC BY-NC 4.0**
  (non-commercial use only). Original data: Ghaderzadeh et al. 2022,
  *Int J Intell Syst* 37:5113–5133, doi:10.1002/int.22753; dataset DOI
  10.34740/KAGGLE/DSV/2175623.
- **This reproduction, EDA, honest-mode rerun, validation and report:** new
  work for the GitHub 200-notebooks project, released under the same
  Apache 2.0 terms as the source notebook. If you reuse this notebook,
  please credit the original Kaggle author (JOHN ANNISH COLIN J) and link
  the source notebook above, and respect the dataset's CC BY-NC 4.0 licence.
