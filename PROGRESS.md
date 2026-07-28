# Project Progress

### Technical Decisions Log
**Sample Rate Standardisation (16 kHz vs 8 kHz):** 
The dataset contains a sample-rate confound (e.g. the `hungry` class was entirely recorded at 8 kHz, while other classes were at 44.1 kHz). Initially, we considered downsampling everything to 8 kHz. However, we ultimately standardised the entire pipeline to **16 kHz** in `src/config.py`. Kept 16 kHz over the originally-planned 8 kHz because it preserves more real spectral detail above 4 kHz without reintroducing the confound, since every file is still resampled to a single uniform rate.

---

### Execution Timeline

- **[2026-07-28] Weeks 1-8 Implementation:**
  - Implemented core infrastructure (`src/config.py`, `src/utils.py`).
  - Built preprocessing pipeline (16 kHz resample, trim, normalize, 7s pad/truncate).
  - Engineered multi-moment feature extraction (~180 acoustic features).
  - Built dataset matrix generator and cached `data/processed/features.csv`.
  - Implemented `StratifiedGroupKFold` hyperparameter tuning.
  - Handled severe class imbalances via `class_weight='balanced'` and manual CV `sample_weight` for XGBoost.
  - Wrote robust single-file inference wrapper (`predict.py`).
  - Added Jupyter percent-cell notebooks in `notebooks/` corresponding to syllabus weeks.
- **[2026-07-28] Audit Fixes (P0/P1):**
  - **P0:** Implemented 4kHz band-cap in preprocessing pipeline to quantify the 8kHz vs 44.1kHz bandwidth confound. The pipeline successfully executed a dual-variant run (baseline vs bandcapped). Macro F1 dropped from ~0.39 to ~0.25, confirming the artifact's impact.
  - **P0:** Replaced training-set predictions with out-of-fold `cross_val_predict` to ensure the confusion matrix accurately reflects generalization performance. Updated notebook 4 captions to match.
  - **P1:** Added `technical_report.md` and `slide_outline.md` summarizing the project and the confound finding.
  - **P1:** Documented a known limitation: XGBoost `sample_weight` during `RandomizedSearchCV` is computed globally on the full label array, which may make hyperparameter selection slightly suboptimal compared to computing per-fold. (Metrics reported by the manual CV loop remain accurate).
- **[2026-07-28] Pending Manual Steps:**
  - Record the 3-minute demo video of `predict.py` running on an unseen `.wav` file as required by the final deliverables.
