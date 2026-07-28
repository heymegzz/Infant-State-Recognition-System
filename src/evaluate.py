"""Model evaluation — metrics, reports, feature importance, learning curves."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, learning_curve

from .config import TrainConfig
from .utils import get_logger

log = get_logger(__name__)


def classification_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")
    return {
        "report": classification_report(y_true, y_pred, target_names=labels,
                                        output_dict=True, zero_division=0),
        "report_str": classification_report(y_true, y_pred, target_names=labels,
                                            zero_division=0),
        "confusion_matrix": cm,
        "confusion_matrix_norm": cm_norm,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def compare_models(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        cv = res["cv_results"]
        rows.append({
            "model": name,
            "cv_f1_macro": f"{cv['test_f1_macro']['mean']:.4f} ± {cv['test_f1_macro']['std']:.4f}",
            "cv_f1_weighted": f"{cv['test_f1_weighted']['mean']:.4f} ± {cv['test_f1_weighted']['std']:.4f}",
            "cv_accuracy": f"{cv['test_accuracy']['mean']:.4f} ± {cv['test_accuracy']['std']:.4f}",
            "best_search_score": round(res["best_score"], 4),
            "_sort_key": cv["test_f1_macro"]["mean"],
        })
    df = pd.DataFrame(rows).sort_values("_sort_key", ascending=False).drop(columns="_sort_key")
    return df.reset_index(drop=True)


def get_feature_importance(
    estimator,
    feature_names: List[str],
    X: np.ndarray,
    y: np.ndarray,
) -> pd.DataFrame:
    """Native importance for tree models, permutation importance otherwise."""
    clf = estimator.named_steps["clf"]

    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    else:
        X_scaled = estimator.named_steps["scaler"].transform(X)
        perm = permutation_importance(clf, X_scaled, y, n_repeats=10,
                                      random_state=42, scoring="f1_macro")
        imp = perm.importances_mean

    return (
        pd.DataFrame({"feature": feature_names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def compute_learning_curve(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: TrainConfig = TrainConfig(),
) -> Dict[str, np.ndarray]:
    cv = StratifiedGroupKFold(n_splits=cfg.n_splits)
    sizes, train_sc, val_sc = learning_curve(
        estimator, X, y, groups=groups,
        cv=cv,
        train_sizes=np.linspace(0.4, 1.0, 6),  # 0.4 floor avoids single-class slices on rare classes
        scoring="f1_macro",
        n_jobs=-1,
        error_score=np.nan,
    )
    return {
        "train_sizes": sizes,
        "train_mean": np.nanmean(train_sc, axis=1),
        "train_std": np.nanstd(train_sc, axis=1),
        "val_mean": np.nanmean(val_sc, axis=1),
        "val_std": np.nanstd(val_sc, axis=1),
    }
