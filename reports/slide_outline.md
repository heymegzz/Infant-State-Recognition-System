# Presentation Outline: Infant State Recognition System
## 10-Slide Deck

---

### Slide 1 — Problem Statement & Industry Context
- Non-verbal infants communicate through distinct cry patterns
- Automated systems can decode acoustic patterns to alert parents
- Goal: classify raw `.wav` recordings into 8 physiological states
- Dataset: Donate-A-Cry corpus (512 files, 8 classes)

### Slide 2 — Preprocessing Pipeline
- Diagram: `raw .wav → 16kHz resample → band-limit → silence trim → normalize → 7s pad/truncate`
- Key decision: uniform resampling eliminates sample-rate as a confound
- Band-limiting option: Butterworth low-pass at 4kHz for controlled experiments

### Slide 3 — Feature Engineering
- 179 acoustic features per recording
- Multi-moment aggregation: mean, std, median, skew, kurtosis
- Feature categories: MFCCs, Δ/ΔΔ-MFCCs, spectral shape, spectral contrast, ZCR, RMS, chroma, tonnetz
- Visual: show MFCC heatmap and mel spectrogram side-by-side

### Slide 4 — Class Imbalance Strategy
- Chart: class distribution bar plot (hungry: 382 vs cold_hot: 7)
- Three-pronged approach:
  1. `class_weight='balanced'` / manual `sample_weight`
  2. Macro F1 as primary metric (not accuracy)
  3. `StratifiedGroupKFold` for augmentation-aware CV

### Slide 5 — Models Compared
- Random Forest: ensemble of decision trees, `class_weight='balanced'`
- SVM (RBF kernel): distance-based, `class_weight='balanced'`
- XGBoost: gradient boosting with per-fold `sample_weight`
- All wrapped in `StandardScaler → Classifier` pipelines to prevent data leakage

### Slide 6 — Results Table
- Model comparison table (macro F1, weighted F1, accuracy)
- Highlight: Random Forest wins with ~0.39 macro F1
- Discuss: why 0.39 is meaningful given 55:1 imbalance (vs ~0.125 random baseline)

### Slide 7 — Confusion Matrix (Out-of-Fold CV)
- Display: normalized confusion matrix from `cross_val_predict`
- Caption: "Computed from out-of-fold predictions — reflects generalization"
- Key observations: which classes confuse the model most

### Slide 8 — The Bandwidth Confound Finding
- The `hungry` class was recorded at 8kHz; all others at 44.1kHz
- Top features: `spec_contrast_5/6` (highest-frequency bands)
- Control experiment: 4kHz band-cap removes the artifact
- Side-by-side macro F1 comparison: baseline vs bandcapped
- This is an honest methodological finding, not a failure

### Slide 9 — Limitations & Future Work
- Small, severely imbalanced dataset
- Classical ML only (CNN/wav2vec2 could improve)
- No data augmentation implemented
- Single-corpus evaluation
- Future: transfer learning, larger datasets, edge deployment (ONNX)

### Slide 10 — Live Inference Demo
- Screenshot: terminal output of `predict("unseen_cry.wav")`
- Show: predicted label, confidence score, per-class probability distribution
- Highlight: single-line API (`from src.predict import predict`)
