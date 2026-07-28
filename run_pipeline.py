#!/usr/bin/env python3
"""Main pipeline — build dataset, train models, evaluate, save artifacts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Paths, TrainConfig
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


def main():
    set_seed(42)
    Paths.ensure_dirs()

    # ── 1. Feature dataset ──────────────────────────────────────────────
    log.info("=== Building Feature Dataset ===")
    df = build_dataset(force_rebuild=False)
    plot_class_distribution(df["label"])

    # ── 2. Sample audio visualizations ──────────────────────────────────
    log.info("=== Audio Visualizations ===")
    sample = next(Paths.raw_data.rglob("*.wav"))
    y, sr = preprocess(sample)
    tag = sample.parent.name
    plot_waveform(y, sr, title=f"Sample ({tag})")
    plot_spectrogram(y, sr, title=f"Sample ({tag})")
    plot_mfcc(y, sr, title=f"Sample ({tag})")

    # ── 3. Train ────────────────────────────────────────────────────────
    log.info("=== Training Models ===")
    X, y_enc, groups, feat_names, le = prepare_data(df)
    results = tune_and_train(X, y_enc, groups)

    # ── 4. Evaluate ─────────────────────────────────────────────────────
    log.info("=== Evaluation ===")
    comparison = compare_models(results)
    comparison.to_csv(Paths.reports / "model_comparison.csv", index=False)
    log.info("\n%s", comparison.to_string(index=False))
    plot_model_comparison(comparison)

    best_name = comparison.iloc[0]["model"]
    best_est = results[best_name]["best_estimator"]
    log.info("Best model: %s", best_name)

    # Confusion matrix (on full training set — primarily for visualization;
    # CV scores above are the real generalization estimate)
    y_pred = best_est.predict(X)
    summary = classification_summary(y_enc, y_pred, le.classes_.tolist())
    log.info("\n%s", summary["report_str"])

    plot_confusion_matrix(summary["confusion_matrix"], le.classes_.tolist(),
                          title=f"{best_name} — Confusion Matrix")
    plot_confusion_matrix(summary["confusion_matrix_norm"], le.classes_.tolist(),
                          title=f"{best_name} — Normalized", normalized=True)

    # Feature importance
    fi = get_feature_importance(best_est, feat_names, X, y_enc)
    fi.to_csv(Paths.reports / "feature_importance.csv", index=False)
    plot_feature_importance(fi)

    # Learning curve
    log.info("Computing learning curve ...")
    lc = compute_learning_curve(best_est, X, y_enc, groups)
    plot_learning_curve(lc, title=f"{best_name} — Learning Curve")

    # ── 5. Save ─────────────────────────────────────────────────────────
    save_model(best_est, le, best_name, feat_names)

    # ── 6. Inference smoke test ─────────────────────────────────────────
    from src.predict import predict
    result = predict(sample, model_name=best_name)
    log.info("Inference test on %s: %s", sample.name, result)

    log.info("=== Done. Figures → %s | Reports → %s ===", Paths.figures, Paths.reports)


if __name__ == "__main__":
    main()
