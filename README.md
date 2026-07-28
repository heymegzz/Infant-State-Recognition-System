# Infant State Recognition System

Acoustic feature classification pipeline that predicts infant physiological states from raw `.wav` recordings.

## Architecture

```
raw .wav
  │
  ├── AudioLoader (librosa, 16 kHz mono)
  ├── SilenceTrimmer (top_db=30)
  ├── PeakNormalize ([-1, 1])
  └── PadOrTruncate (7s fixed window)
        │
        ▼
  FeatureExtractor (~180 features)
  ├── MFCCs (13 coefficients × 5 moments)
  ├── Δ / ΔΔ MFCCs (13 × 2 moments each)
  ├── Spectral: centroid, bandwidth, rolloff, flatness, contrast
  ├── ZCR, RMS energy
  └── Chroma (12-bin), Tonnetz (6-dim)
        │
        ▼
  StandardScaler → Classifier → Decoded Label + Confidence
```

## Dataset

**Donate-A-Cry Baby Cry Sense Dataset** (Kaggle) — 512 recordings across 8 classes:

| Class | Samples |
|---|---|
| hungry | 382 |
| discomfort | 30 |
| tired | 28 |
| scared | 20 |
| burping | 18 |
| belly_pain | 16 |
| lonely | 11 |
| cold_hot | 7 |

Severe class imbalance (55:1 ratio) is handled via `class_weight='balanced'`, `sample_weight`, and macro F1 scoring.

## Project Structure

```
├── data/raw/                  # Raw wav files (gitignored)
├── data/processed/            # Cached feature CSV
├── src/
│   ├── config.py              # All parameters (no magic numbers)
│   ├── utils.py               # Logging, seeding, timing
│   ├── preprocessing.py       # Audio loading pipeline
│   ├── feature_extraction.py  # Acoustic feature computation
│   ├── dataset_builder.py     # File discovery + feature caching
│   ├── train.py               # Model registry + hyperparameter search
│   ├── evaluate.py            # Metrics, confusion matrix, importance
│   ├── visualization.py       # All plots (audio + model eval)
│   └── predict.py             # Inference engine
├── models/                    # Saved pipelines (.joblib)
├── figures/                   # Generated plots
├── reports/                   # CSV reports
├── run_pipeline.py            # Main orchestrator
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place dataset in data/raw/ (unzip Kaggle download)
unzip archive.zip -d data/raw/

# 3. Run the full pipeline
python run_pipeline.py

# 4. Single-file inference
python -c "from src.predict import predict; print(predict('path/to/cry.wav'))"
```

## Models

Three classifiers are trained with `RandomizedSearchCV` over `StratifiedGroupKFold` (5-fold):

| Model | Key Properties |
|---|---|
| **Random Forest** | `class_weight='balanced'`, native feature importance |
| **SVM (RBF)** | `class_weight='balanced'`, `probability=True` |
| **XGBoost** | `sample_weight` for class balance, gradient boosting |

### Data Leakage Prevention

- Augmented files (`generated[N]_*`) are grouped with their source recording
- `StratifiedGroupKFold` ensures no group crosses fold boundaries
- `StandardScaler` is inside the `sklearn.Pipeline` — fitted only on training folds

## Feature Engineering

~180 acoustic features per recording:

| Feature Group | Count | Aggregation |
|---|---|---|
| MFCCs (1-13) | 65 | mean, std, median, skew, kurtosis |
| Δ-MFCCs | 26 | mean, std |
| ΔΔ-MFCCs | 26 | mean, std |
| Spectral shape | 8 | mean, std |
| Spectral contrast | 14 | mean, std |
| ZCR + RMS | 4 | mean, std |
| Chroma | 24 | mean, std |
| Tonnetz | 12 | mean, std |

## Evaluation Metrics

- Per-class Precision / Recall / F1
- Macro F1, Weighted F1, Accuracy
- Confusion Matrix (raw + normalized)
- Cross-validation fold-level scores
- Feature importance ranking
- Learning curves
- Model comparison table

## Inference

```python
from src.predict import predict

result = predict("baby_cry.wav")
# {
#   "label": "hungry",
#   "confidence": 0.87,
#   "probabilities": {"belly_pain": 0.02, "hungry": 0.87, ...}
# }
```

## Future Improvements

- Mel-spectrogram CNN (transfer learning with pretrained audio models)
- Data augmentation (time stretch, pitch shift, noise injection)
- Larger, more balanced dataset collection
- ONNX export for edge deployment
- Real-time streaming inference
- Attention-based temporal modeling
