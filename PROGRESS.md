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
- **[2026-07-28] Pipeline Execution & Verification:**
  - Full pipeline successfully executed end-to-end on real dataset via `run_pipeline.py`.
  - XGBoost CV loop corrected to apply sample weights per fold, raising its Macro F1 from ~0.24 to ~0.32.
  - Learning curve generation hardened to avoid single-class slices on the rare `cold_hot` class.
  - Inference engine hardened to rely on explicit persisted feature names rather than dict insertion order.
  - Generated reports (`reports/`) and figures (`figures/`) successfully committed.
