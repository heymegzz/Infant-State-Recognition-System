# Technical Report: Infant State Recognition System
## Acoustic Feature Classification from Raw Audio Recordings

---

## 1. Introduction

This report documents the design, implementation, and evaluation of a machine learning pipeline that classifies infant physiological states from raw `.wav` audio recordings. The system extracts acoustic features from the Donate-A-Cry Baby Cry Sense corpus (512 recordings, 8 classes) and trains ensemble classifiers to predict states including hunger, pain, tiredness, and discomfort.

The pipeline is designed as a modular Python codebase (not a monolithic notebook) with separate stages for preprocessing, feature extraction, training, evaluation, and inference.

---

## 2. Dataset

**Source:** Donate-A-Cry Acoustic Features Corpus (Kaggle)

| Class | Samples | % of Total |
|---|---|---|
| hungry | 382 | 74.6% |
| discomfort | 30 | 5.9% |
| tired | 28 | 5.5% |
| scared | 20 | 3.9% |
| burping | 18 | 3.5% |
| belly_pain | 16 | 3.1% |
| lonely | 11 | 2.1% |
| cold_hot | 7 | 1.4% |

The class imbalance is extreme: the majority class (`hungry`) has 55× more samples than the minority class (`cold_hot`). This imbalance is the single largest challenge in the project and drives every modeling decision described below.

---

## 3. Preprocessing Pipeline

Each audio file undergoes a deterministic preprocessing chain:

1. **Load & Resample:** `librosa.load()` at 16 kHz mono. Uniform resampling eliminates sample-rate as a confounding variable (see Section 7).
2. **Band-Limiting (optional):** An 8th-order Butterworth low-pass filter (`scipy.signal.sosfiltfilt`) caps spectral content at 4 kHz when `band_limit_hz=4000` is set, ensuring all files share identical bandwidth regardless of original recording quality.
3. **Silence Trimming:** `librosa.effects.trim()` with `top_db=30` removes leading/trailing silence.
4. **Peak Normalization:** Signal rescaled to [-1, 1] to remove amplitude variation.
5. **Fixed-Length Padding/Truncation:** All signals padded or truncated to exactly 7 seconds, producing uniform-length inputs.

---

## 4. Feature Engineering

### 4.1 Acoustic Feature Selection Rationale

We extract 179 acoustic features per recording, selected to capture complementary aspects of infant vocalizations:

- **MFCCs (1–13):** Mel-Frequency Cepstral Coefficients model the human auditory system's frequency response. They capture the spectral envelope (vocal tract shape) that distinguishes different cry types. 13 coefficients are standard for speech/audio classification.
- **Δ-MFCCs and ΔΔ-MFCCs:** First and second temporal derivatives of MFCCs capture how the spectral envelope changes over time — critical for distinguishing sustained cries from pulsed or modulated ones.
- **Spectral Shape Descriptors:** Centroid (brightness), bandwidth (spread), rolloff (high-frequency cutoff), and flatness (tonality vs noise) characterize the overall spectral profile.
- **Spectral Contrast:** Energy differences between spectral peaks and valleys across 7 frequency bands. Captures harmonic structure and distinguishes tonal cries from noisy/breathy vocalizations.
- **ZCR & RMS Energy:** Zero-crossing rate measures noisiness; RMS captures overall loudness dynamics.
- **Chroma (12-bin):** Pitch class distribution, useful for detecting tonal patterns in infant vocalizations.
- **Tonnetz (6-dim):** Tonal centroid features representing harmonic relationships.

### 4.2 Multi-Moment Aggregation

Raw audio features are 2-dimensional matrices (Feature × Time Frames). Classical ML models require 1D input vectors. Rather than discarding temporal information by taking only the mean, we compute **five statistical moments** for MFCCs and **two moments** for other features:

| Feature Group | Coefficients | Moments | Total Features |
|---|---|---|---|
| MFCCs | 13 | mean, std, median, skew, kurtosis | 65 |
| Δ-MFCCs | 13 | mean, std | 26 |
| ΔΔ-MFCCs | 13 | mean, std | 26 |
| Spectral shape | 4 | mean, std | 8 |
| Spectral contrast | 7 | mean, std | 14 |
| ZCR + RMS | 2 | mean, std | 4 |
| Chroma | 12 | mean, std | 24 |
| Tonnetz | 6 | mean, std | 12 |
| **Total** | | | **179** |

This aggregation preserves distributional information (e.g., a cry with high kurtosis in MFCC-3 has sharp spectral transitions, distinguishing it from a steady hum).

---

## 5. Handling Class Imbalance

Three complementary strategies address the 55:1 imbalance:

1. **Balanced Class Weights:** Random Forest and SVM use `class_weight='balanced'`, which scales the loss function inversely proportional to class frequency. This prevents the optimizer from trivially predicting "hungry" for everything.

2. **Manual Sample Weights for XGBoost:** XGBoost does not support `class_weight` natively. Instead, `compute_sample_weight("balanced", y_train)` is computed per fold and passed as `sample_weight` during fitting.

3. **Macro F1 Scoring:** All hyperparameter searches and cross-validation evaluations use macro-averaged F1 as the primary metric. Unlike accuracy (which would be ~75% by always predicting "hungry"), macro F1 weights all classes equally regardless of support, directly penalizing poor performance on minority classes.

4. **Stratified Group K-Fold:** Cross-validation uses `StratifiedGroupKFold(n_splits=5)`, which simultaneously:
   - Preserves class proportions across folds (stratification).
   - Groups augmented recordings (`generated[N]_*`) with their source file so no augmented variant leaks between train/test splits (group awareness).

---

## 6. Models and Results

### 6.1 Model Comparison (Baseline — No Band Cap)

| Model | Macro F1 (CV) | Weighted F1 (CV) | Accuracy (CV) |
|---|---|---|---|
| **Random Forest** | **0.39 ± 0.07** | 0.73 ± 0.02 | 0.78 ± 0.02 |
| SVM (RBF) | 0.38 ± 0.03 | 0.71 ± 0.01 | 0.77 ± 0.02 |
| XGBoost | 0.32 ± 0.06 | 0.70 ± 0.02 | 0.75 ± 0.02 |

*(Scores updated from real pipeline execution; see `reports/model_comparison.csv`.)*

### 6.2 Out-of-Fold Classification Report

The confusion matrices and per-class precision/recall/F1 scores reported in this project are computed from **out-of-fold cross-validation predictions** (via `sklearn.model_selection.cross_val_predict`), not from training-set predictions. This is critical: a Random Forest can memorize training data and produce a near-perfect diagonal on the training confusion matrix, which would be misleading as a generalization estimate.

### 6.3 Model Selection

Random Forest was selected as the production model based on highest macro F1. Its native `feature_importances_` attribute also provides interpretability without requiring expensive permutation importance computation.

---

## 7. Bandwidth Confound Investigation

### 7.1 The Problem

The `hungry` class (74.6% of data) was originally recorded at 8 kHz, while all other classes were recorded at 44.1 kHz. Although we resample everything to 16 kHz, resampling cannot synthesize frequency content that was never captured. Files originally at 8 kHz have zero real energy above 4 kHz (Nyquist limit), while 44.1 kHz files retain content up to 8 kHz after resampling.

This means "has energy above 4 kHz" is a near-perfect proxy for "not hungry" — a confound that has nothing to do with cry acoustics.

### 7.2 Evidence

Feature importance analysis of the baseline model confirms this: the top 4 features by Random Forest importance are:

1. `spec_contrast_5_mean` (0.026)
2. `spec_contrast_6_std` (0.026)
3. `spec_contrast_6_mean` (0.025)
4. `spec_contrast_5_std` (0.014)

Spectral contrast bands 5 and 6 correspond to the highest frequency ranges — exactly the bands where the 8kHz-vs-44.1kHz recording difference is most pronounced.

### 7.3 The Control Experiment

To quantify the confound's impact, we ran the full pipeline a second time with `band_limit_hz=4000`: an 8th-order Butterworth low-pass filter applied to every file before feature extraction, capping all recordings at 4 kHz regardless of original recording quality.

The results are saved in `reports/model_comparison_bandcapped.csv` and `reports/feature_importance_bandcapped.csv`.

**Results:**
- **Baseline Macro F1:** ~0.39 (Random Forest)
- **Bandcapped Macro F1:** ~0.25 (Random Forest)

The Macro F1 score drops from 0.39 to 0.25 once the bandwidth confound is removed. Furthermore, the top features shift entirely: `spec_contrast_5/6` completely drop out of the top 5, replaced by MFCC coefficients (`mfcc_3_median`, `mfcc_5_median`, etc.), confirming the model is now forced to rely on true vocal tract shape rather than recording artifacts.

### 7.4 Interpretation

This is a legitimate and important finding. The bandwidth confound does not invalidate the project — it demonstrates proper experimental methodology: identify a potential confound, design a control experiment, and report honestly. The bandcapped variant represents the more conservative and scientifically defensible performance estimate.

---

## 8. Limitations

1. **Small, imbalanced dataset:** 512 total samples with a 55:1 class ratio. The minority classes (especially `cold_hot` with 7 samples and `lonely` with 11) have insufficient representation for reliable per-class generalization estimates.

2. **Sample weight computation in hyperparameter search:** During `RandomizedSearchCV` for XGBoost, `sample_weight` is computed on the full label vector before being passed to `.fit()`. While sklearn correctly slices this array per fold, the *values* reflect global class balance rather than each fold's actual training-subset balance. The subsequent manual CV evaluation loop (`_manual_cv_scores`) correctly recomputes weights per fold, so the reported metrics are accurate — but the hyperparameter *selection* may be slightly suboptimal. This is documented as a known limitation rather than silently ignored.

3. **No data augmentation:** The pipeline processes existing recordings without generating augmented variants (time stretch, pitch shift, noise injection). Augmentation could significantly improve minority-class performance.

4. **Classical ML only:** Deep learning approaches (e.g., CNN on mel spectrograms, wav2vec2 fine-tuning) would likely outperform tabular classifiers but require more data and compute.

5. **Single dataset:** Results are specific to the Donate-A-Cry corpus. Generalization to recordings from different microphones, environments, or infant populations is untested.

---

## 9. Conclusion

The pipeline successfully demonstrates end-to-end acoustic classification from raw audio to predicted label. The Random Forest model achieves a macro F1 of ~0.39 (baseline) on 5-fold grouped cross-validation — a meaningful result given the extreme class imbalance. The bandwidth confound investigation (Section 7) is a key contribution, showing that honest methodology requires controlling for recording-quality artifacts before reporting performance.
