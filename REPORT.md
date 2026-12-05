# Leukemia Classification — DCT + LBP + PCA + SVM

## 1. Title

**Leukemia classification from microscopic blood-smear images: DCT band energies, uniform LBP texture, colour moments and an Otsu cell mask, classified with a tuned RBF support-vector machine.**

Four classes: Benign, [Malignant] early Pre-B, [Malignant] Pre-B, [Malignant] Pro-B (acute lymphoblastic leukemia subtypes).

## 2. Abstract

This notebook classifies microscopic blood-smear images into four classes — one benign class and three malignant acute lymphoblastic leukemia (ALL) subtypes — from 3,242 images. Each image is reduced to 39 hand-built features: 17 DCT band energies, a 10-bin uniform local binary pattern (LBP) histogram, 4 intensity statistics, 7 colour moments from the original RGB smear, and the fraction of the image covered by an Otsu cell mask. The split comes first: the data is divided 80/20 (stratified, seed 42) and the scaler and PCA are fitted on training images only, so no test image shapes the transformation. Three models are compared on the held-out test set of 649 images: a tuned RBF support-vector machine, a random forest, and logistic regression. The tuned SVM is best, with **test accuracy 0.9707** and **macro-F1 0.9658**. A final check on three held-out test images (first Benign, first early Pre-B, first Pre-B) gives **3/3 correct**. This is a modelling exercise on one image collection, not a diagnostic tool.

## 3. Gap

The gap is a leakage gap in the standard pipeline for this dataset, and it is verified from the pipeline's own structure, not guessed. The standard pipeline fitted its scaler and PCA on **all** images before the train/test split. That is leakage: the test images shape the transformation that is then used to score them, so the reported accuracy is flattered. The earlier pipeline reported around 98% validation accuracy under that setup; that number is the earlier pipeline's own report and was not re-measured here, so it is not presented as a result of this work.

Accuracy also hides the weak spot. Benign images are only 512 of 3,242 (15.79%), while malignant images outnumber them more than five to one. A single accuracy number lets a weak benign class hide behind the three large malignant classes. The honest fix is twofold: split first and fit everything on training images only, and report macro-F1 and per-class recall alongside accuracy so every class counts equally.

## 4. Innovation

- **Split first, transform second.** The 80/20 stratified split happens before any scaler or PCA is fitted. The scaler and PCA see only the 2,593 training images; the 649 test images stay untouched until evaluation.
- **An own 39-feature set built for what blast cells actually differ in.** DCT band energies capture texture at different scales; uniform LBP captures local texture; and two additions a grayscale-only pipeline never used — colour moments from the original RGB smear (staining differs by class) and the fraction of the image the Otsu cell mask covers (cell size and density differ by class).
- **Macro-F1 and per-class recall as the headline numbers**, so the small Benign class cannot hide behind overall accuracy. Benign recall is reported for every model.
- **Balanced class weights** in all three models, so the minority Benign class is not swamped by the three malignant classes.
- **A fixed-rule final check.** The prediction demo uses the first test image of each of three classes — a fixed rule, no cherry-picking.

## 5. Methodology

1. **Load and count.** The four class folders are counted: Benign 512, early Pre-B 979, Pre-B 955, Pro-B 796 (3,242 images total). Two sample images per class are plotted.
2. **Feature extraction (39 numbers per image).** Each image is resized to 128×128. Contrast is enhanced with CLAHE (adaptive histogram equalisation) and an Otsu threshold gives a cell mask. The features are:
   - **DCT band energies (17):** the discrete cosine transform of the top-left 64×64 block, summarised as log-energy in 16 frequency bands plus the DC coefficient.
   - **Uniform LBP histogram (10):** local binary patterns (P=8, R=1, uniform method), 10-bin density histogram.
   - **Intensity statistics (4):** mean, standard deviation, max, min of the enhanced grayscale image.
   - **Colour moments (7):** mean and standard deviation of red, green and blue in the original smear, plus the red/blue ratio.
   - **Cell-mask fraction (1):** the fraction of the image the Otsu threshold calls cell.
3. **Cache.** The extracted features were computed once and cached in `features.csv` (3,242 rows × 39 columns, 0 missing values). The notebook loads the cached file when it is present instead of re-extracting features from the images; the extractor code itself is in the notebook, so the features can be rebuilt from the images at any time.
4. **Split.** Stratified 80/20 split, seed 42: 2,593 training images, 649 test images. The split happens before the scaler and PCA are fitted.
5. **Pipelines.** Each model sits behind the same preprocessing: `StandardScaler` followed by `PCA` keeping 95% of variance (11 components in the SVM pipeline), both fitted on training images only.
6. **Models.**
   - **SVM (RBF, tuned):** grid search over C in [1, 10, 50] and gamma in [scale, 0.01, 0.001], 3-fold cross-validation, macro-F1 scoring. Best parameters: C=10, gamma=scale.
   - **Random Forest:** 300 trees, balanced subsample class weight.
   - **Logistic Regression:** max 2,000 iterations, balanced class weight.
7. **Evaluation.** Accuracy, macro-F1, weighted F1 and benign recall on the held-out test set; a full per-class classification report and confusion matrix for the best model; train accuracy vs test accuracy for every model; and a final 3-image prediction check.

## 6. Dataset

Blood Cell Cancer (ALL): microscopic blood-smear images in four class folders, 3,242 JPG images.

| Class | Images | Share |
|---|---|---|
| Benign | 512 | 15.79% |
| [Malignant] early Pre-B | 979 | 30.20% |
| [Malignant] Pre-B | 955 | 29.46% |
| [Malignant] Pro-B | 796 | 24.55% |
| **Total** | **3,242** | **100%** |

Split (stratified, seed 42): 2,593 training images, 649 test images.

| Class | Test images |
|---|---|
| Benign | 103 |
| [Malignant] early Pre-B | 196 |
| [Malignant] Pre-B | 191 |
| [Malignant] Pro-B | 159 |
| **Total** | **649** |

Feature matrix: 3,242 rows × 39 columns, 0 missing values. One collection from one release: a model trained on these slides has never seen another hospital's microscope, stain or camera.

## 7. Results

### Model comparison (held-out test set, n = 649)

| Model | Accuracy | F1 macro | F1 weighted | Recall (Benign) |
|---|---|---|---|---|
| **SVM (RBF, tuned)** | **0.9707** | **0.9658** | **0.9708** | **0.9320** |
| Random Forest | 0.9584 | 0.9540 | 0.9586 | 0.9126 |
| Logistic Regression | 0.9445 | 0.9386 | 0.9452 | 0.9320 |

![Model comparison — accuracy and macro-F1 on the held-out test set (n=649)](figures/model-comparison.png)

### Per-class results — best model, SVM (RBF, tuned)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Benign | 0.9057 | 0.9320 | 0.9187 | 103 |
| [Malignant] early Pre-B | 0.9688 | 0.9490 | 0.9588 | 196 |
| [Malignant] Pre-B | 0.9947 | 0.9895 | 0.9921 | 191 |
| [Malignant] Pro-B | 0.9876 | 1.0000 | 0.9938 | 159 |
| **Macro average** | **0.9642** | **0.9676** | **0.9658** | **649** |
| **Weighted average** | **0.9710** | **0.9707** | **0.9708** | **649** |

Accuracy: **0.9707** on 649 held-out test images. The weakest class is Benign (F1 0.9187, precision 0.9057): 7 of the 103 benign test images are misclassified, and 10 early Pre-B images are predicted as Benign. Pro-B is perfectly recalled (159/159) and Pre-B nearly so (189/191).

### Confusion matrix — best model, SVM (RBF, tuned), test set

![Confusion matrix — SVM (RBF, tuned) on the held-out test set](figures/confusion-matrix-svm.png)

| Actual \ Predicted | Benign | early Pre-B | Pre-B | Pro-B |
|---|---|---|---|---|
| Benign | **96** | 5 | 1 | 1 |
| [Malignant] early Pre-B | 10 | **186** | 0 | 0 |
| [Malignant] Pre-B | 0 | 1 | **189** | 1 |
| [Malignant] Pro-B | 0 | 0 | 0 | **159** |

Diagonal (correct): 96 + 186 + 189 + 159 = 630 of 649 = 0.9707. The main confusion is between Benign and early Pre-B (5 + 10 images), the two closest classes; Pre-B and Pro-B are almost never confused with anything else.

## 8. Validation

### Cross-validation

The SVM was tuned with 3-fold cross-validation on the training set, scoring macro-F1. Best cross-validated macro-F1: **0.9778** (C=10, gamma=scale). The held-out test macro-F1 of 0.9658 is 0.0120 below the cross-validated value — close, and in the expected direction (tuning scores run slightly optimistic).

### Train/test gap

| Model | Train accuracy | Test accuracy | Gap |
|---|---|---|---|
| SVM (RBF, tuned) | 0.9923 | 0.9707 | +0.0216 |
| Random Forest | 1.0000 | 0.9584 | +0.0416 |
| Logistic Regression | 0.9391 | 0.9445 | −0.0055 |

### Over/underfit verdict

**The best model (SVM) generalises well — no serious overfitting and no underfitting.** Its train–test gap is only +0.0216 (2.16 points), its test accuracy (0.9707) sits close to its cross-validated macro-F1 (0.9778), and its test macro-F1 (0.9658) is the best of the three models. Random Forest overfits more: it memorises the training set (train accuracy 1.0000) and drops 4.16 points on test. Logistic Regression shows no overfitting at all (train slightly below test) but scores lowest on test — it underfits relative to the SVM. The SVM is the right balance: it fits the training data (0.9923) without memorising it.

Two honest limits on this verdict: the split is a single 80/20 split (seed 42), and all 3,242 images come from one collection, so the numbers say how the model generalises within this collection, not to another hospital's slides.

## 9. Final prediction demo + verdict

The best model (SVM, RBF, tuned) is run on three held-out test images chosen by a fixed rule — the first test image of each of three classes, no cherry-picking:

| Test row | Predicted | True | Verdict |
|---|---|---|---|
| #1 | Benign | Benign | CORRECT |
| #2 | [Malignant] early Pre-B | [Malignant] early Pre-B | CORRECT |
| #0 | [Malignant] Pre-B | [Malignant] Pre-B | CORRECT |

**Final check: 3/3 correct.**

**Verdict:** the demo agrees with the full test results. The best model scores 0.9707 accuracy and 0.9658 macro-F1 on 649 held-out test images, generalises with only a 2.16-point train–test gap, and answers all three fixed-rule demo images correctly. The model is sound for this collection; its weakest point is the Benign class (recall 0.9320, precision 0.9057), where benign and early Pre-B slides are most often confused.

## 10. Future plan

- **External validation.** Test the trained model on blood-smear slides from a different hospital, microscope, stain and camera. The current numbers describe one collection only.
- **Fix the Benign weakness.** Benign vs early Pre-B is the main confusion (15 images). Try finer texture features at more scales, a dedicated benign-vs-malignant first stage, or more benign training images.
- **Probability calibration.** The SVM gives hard predictions; calibrating its outputs would give a confidence per slide, which matters more than a bare label for any screening use.
- **Compare with a convolutional network on the raw images.** The 39 hand-built features reach 0.9707; a CNN could test whether learned features beat them — with the same split-first rule, so the comparison stays honest.
- **Repeated splits.** Replace the single 80/20 split with repeated stratified splits to put error bars on the 0.9707 test accuracy.
- **More data, balanced classes.** 512 benign images against ~950 per malignant class limits the minority class; a larger, more balanced collection is the simplest way to lift benign recall.

## 11. References

- Discrete cosine transform band energies for texture description; uniform local binary patterns for microscopy texture (Ojala, Pietikäinen & Harwood method).
- Otsu thresholding for the cell mask; CLAHE (contrast-limited adaptive histogram equalisation) for contrast enhancement.
- scikit-learn documentation: `SVC` (RBF kernel), `GridSearchCV`, `RandomForestClassifier`, `LogisticRegression`, `PCA`, `StandardScaler`, `StratifiedKFold`, `train_test_split`.
- scikit-image documentation: `local_binary_pattern`, `threshold_otsu`, `equalize_adapthist`.
- SciPy documentation: `scipy.fftpack.dct`.
- Dataset: Blood Cell Cancer (ALL), 3,242 microscopic blood-smear images in four class folders (Benign, early Pre-B, Pre-B, Pro-B).

## 12. Reproducibility

- **Notebook:** `07-leukemia-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, 0 error outputs, executed end to end. The last cell is the final prediction check (3/3 correct).
- **Environment:** Python with NumPy, pandas, Matplotlib, Seaborn, Pillow, SciPy, scikit-image and scikit-learn.
- **Fixed seeds:** `random_state=42` for the split, the PCA, the SVM grid search and the random forest, so the split and the models are repeatable.
- **Features:** the feature extractor is in the notebook (128×128 resize, CLAHE, Otsu mask, DCT on the top-left 64×64 block, uniform LBP P=8 R=1). Features were extracted once and cached in `features.csv` (3,242 rows × 39 columns, 0 missing values); the notebook loads the cached file when it is present instead of re-extracting. Running the notebook end to end needs the four class image folders; the cached feature file lets the training part skip the extraction step.
- **Split:** stratified 80/20, seed 42 — 2,593 training images, 649 test images. Scaler and PCA are fitted on training images only.
- **Best model:** SVM, RBF kernel, C=10, gamma=scale, class weight balanced; PCA keeps 95% of variance (11 components). Grid search: C in [1, 10, 50], gamma in [scale, 0.01, 0.001], 3-fold cross-validation, macro-F1 scoring, best cross-validated macro-F1 0.9778.
- **Results file:** `results_summary.csv` holds the three models' test accuracy, macro-F1, weighted F1 and benign recall exactly as printed by the notebook.
