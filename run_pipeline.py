#!/usr/bin/env python3
"""Main pipeline — build dataset, train models, evaluate, save artifacts.

Runs two variants:
  Variant A (baseline): band_limit_hz=None — no spectral cap
  Variant B (bandcapped): band_limit_hz=4000 — 4kHz low-pass removes bandwidth confound
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src.config import AudioConfig, Paths, TrainConfig
from src.dataset_builder import build_dataset
from src.evaluate import (
    classification_summary,
    compare_models,
    compute_learning_curve,
    get_feature_importance,
)
from src.preprocessing import preprocess
from src.train import prepare_data, save_model, tune_and_train
from src.utils import get_logger, set_seed
from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_learning_curve,
    plot_mfcc,
    plot_model_comparison,
    plot_spectrogram,
    plot_waveform,
)

log = get_logger("pipeline")


def run_variant(
    audio_cfg: AudioConfig,
    variant_label: str,
    suffix: str = "",
    is_primary: bool = True,
):
    """Execute one full pipeline variant.

    Args:
        audio_cfg: AudioConfig with optional band_limit_hz.
        variant_label: Human-readable name for logging.
        suffix: Appended to output filenames (e.g. '_bandcapped').
        is_primary: If True, save model artifacts and run inference smoke test.
    """
    log.info("====== Running variant: %s ======", variant_label)
    set_seed(42)
    Paths.ensure_dirs()

    # ── 1. Feature dataset ──────────────────────────────────────────────
    cache_name = f"features{suffix}.csv"
    cache_path = Paths.processed / cache_name
    log.info("Building feature dataset → %s", cache_path)
    df = build_dataset(audio_cfg=audio_cfg, cache_path=cache_path, force_rebuild=True)
    plot_class_distribution(df["label"], suffix=suffix)

    # ── 2. Sample audio visualizations ──────────────────────────────────
    sample = next(Paths.raw_data.rglob("*.wav"))
    y, sr = preprocess(sample, audio_cfg)
    tag = sample.parent.name
    plot_waveform(y, sr, title=f"Sample ({tag})", suffix=suffix)
    plot_spectrogram(y, sr, title=f"Sample ({tag})", suffix=suffix)
    plot_mfcc(y, sr, title=f"Sample ({tag})", suffix=suffix)

    # ── 3. Train ────────────────────────────────────────────────────────
    log.info("Training models ...")
    X, y_enc, groups, feat_names, le = prepare_data(df)
    results = tune_and_train(X, y_enc, groups)

    # ── 4. Evaluate ─────────────────────────────────────────────────────
    log.info("Evaluating ...")
    comparison = compare_models(results)
    comparison.to_csv(Paths.reports / f"model_comparison{suffix}.csv", index=False)
    log.info("\n%s", comparison.to_string(index=False))
    plot_model_comparison(comparison, suffix=suffix)

    best_name = comparison.iloc[0]["model"]
    best_est = results[best_name]["best_estimator"]
    log.info("Best model: %s", best_name)

    # Out-of-fold predictions for generalization-accurate confusion matrix
    cv = StratifiedGroupKFold(n_splits=TrainConfig.n_splits)
    y_oof = cross_val_predict(best_est, X, y_enc, groups=groups, cv=cv, n_jobs=-1)
    summary = classification_summary(y_enc, y_oof, le.classes_.tolist())
    log.info("\n%s", summary["report_str"])

    plot_confusion_matrix(summary["confusion_matrix"], le.classes_.tolist(),
                          title=f"{best_name} — OOF Confusion Matrix", suffix=suffix)
    plot_confusion_matrix(summary["confusion_matrix_norm"], le.classes_.tolist(),
                          title=f"{best_name} — OOF Normalized", normalized=True, suffix=suffix)

    # Feature importance
    fi = get_feature_importance(best_est, feat_names, X, y_enc)
    fi.to_csv(Paths.reports / f"feature_importance{suffix}.csv", index=False)
    plot_feature_importance(fi, suffix=suffix)

    log.info("Top 5 features%s:", f" ({variant_label})" if suffix else "")
    for _, row in fi.head(5).iterrows():
        log.info("  %s: %.6f", row["feature"], row["importance"])

    # Learning curve
    log.info("Computing learning curve ...")
    lc = compute_learning_curve(best_est, X, y_enc, groups)
    plot_learning_curve(lc, title=f"{best_name} — Learning Curve", suffix=suffix)

    # ── 5. Save (primary variant only) ──────────────────────────────────
    if is_primary:
        save_model(best_est, le, best_name, feat_names)

        # Inference smoke test
        from src.predict import predict
        result = predict(sample, model_name=best_name)
        log.info("Inference test on %s: %s", sample.name, result)

    log.info("=== Variant '%s' done. ===", variant_label)
    return comparison


def main():
    # ── Variant A: Baseline (no band-limiting) ──────────────────────────
    baseline_comp = run_variant(
        AudioConfig(),
        variant_label="baseline (16kHz, no band cap)",
        suffix="",
        is_primary=True,
    )

    # ── Variant B: Band-capped at 4kHz ──────────────────────────────────
    bandcap_comp = run_variant(
        AudioConfig(band_limit_hz=4000),
        variant_label="bandcapped (4kHz low-pass)",
        suffix="_bandcapped",
        is_primary=False,
    )

    # ── Side-by-side comparison ─────────────────────────────────────────
    log.info("====== Bandwidth Confound Comparison ======")
    log.info("Baseline:\n%s", baseline_comp.to_string(index=False))
    log.info("Bandcapped (4kHz):\n%s", bandcap_comp.to_string(index=False))
    log.info("=== All done. Figures → %s | Reports → %s ===", Paths.figures, Paths.reports)


if __name__ == "__main__":
    main()
