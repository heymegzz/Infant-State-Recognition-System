"""Model training with group-aware stratified CV and hyperparameter search."""

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from .config import Paths, TrainConfig
from .utils import get_logger, set_seed

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameter search spaces
# ---------------------------------------------------------------------------
RF_PARAMS = {
    "clf__n_estimators": randint(100, 500),
    "clf__max_depth": [None, 10, 20, 30, 50],
    "clf__min_samples_split": randint(2, 20),
    "clf__min_samples_leaf": randint(1, 10),
    "clf__max_features": ["sqrt", "log2", None],
}

SVM_PARAMS = {
    "clf__C": uniform(0.1, 100),
    "clf__gamma": ["scale", "auto"] + list(np.logspace(-4, -1, 10).round(6)),
    "clf__kernel": ["rbf"],
}

try:
    from xgboost import XGBClassifier
    _XGB_OK = True
    XGB_PARAMS = {
        "clf__n_estimators": randint(100, 500),
        "clf__max_depth": randint(3, 12),
        "clf__learning_rate": uniform(0.01, 0.3),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__min_child_weight": randint(1, 10),
    }
except ImportError:
    _XGB_OK = False
    XGB_PARAMS = {}


def _pipe(clf) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _model_registry() -> Dict[str, Tuple[Pipeline, Dict, bool]]:
    """Return {name: (pipeline, param_dist, needs_sample_weight)}."""
    reg: Dict[str, Tuple[Pipeline, Dict, bool]] = {
        "random_forest": (
            _pipe(RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=42)),
            RF_PARAMS, False,
        ),
        "svm": (
            _pipe(SVC(class_weight="balanced", probability=True, random_state=42)),
            SVM_PARAMS, False,
        ),
    }
    if _XGB_OK:
        reg["xgboost"] = (
            _pipe(XGBClassifier(eval_metric="mlogloss", n_jobs=-1, random_state=42)),
            XGB_PARAMS, True,  # XGB has no class_weight, needs sample_weight
        )
    return reg


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def prepare_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list, LabelEncoder]:
    """Split DataFrame into X, y, groups, feature_names, label_encoder."""
    meta = {"label", "group", "filename"}
    feat_cols = [c for c in df.columns if c not in meta]

    X = df[feat_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    groups = df["group"].values

    log.info("Data: X=%s, %d classes %s", X.shape, len(le.classes_), le.classes_.tolist())
    return X, y, groups, feat_cols, le


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def tune_and_train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: TrainConfig = TrainConfig(),
) -> Dict[str, Dict[str, Any]]:
    """Hyperparameter search + cross-validated evaluation for all models."""
    set_seed(cfg.seed)
    registry = _model_registry()
    results = {}

    for name, (pipeline, param_dist, needs_sw) in registry.items():
        log.info("Training %s ...", name)

        fit_kw: Dict[str, Any] = {}
        if needs_sw:
            fit_kw["clf__sample_weight"] = compute_sample_weight("balanced", y)

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_dist,
            n_iter=cfg.n_iter_search,
            cv=StratifiedGroupKFold(n_splits=cfg.n_splits),
            scoring=cfg.scoring,
            random_state=cfg.seed,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y, groups=groups, **fit_kw)

        cv_scores = cross_validate(
            search.best_estimator_, X, y, groups=groups,
            cv=StratifiedGroupKFold(n_splits=cfg.n_splits),
            scoring=["f1_macro", "f1_weighted", "accuracy"],
            return_train_score=True,
        )

        results[name] = {
            "best_estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "best_score": search.best_score_,
            "cv_results": {
                k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "folds": v.tolist()}
                for k, v in cv_scores.items()
            },
        }
        log.info("  %s  best %s = %.4f", name, cfg.scoring, search.best_score_)

    return results


def save_model(
    estimator: Pipeline,
    label_encoder: LabelEncoder,
    name: str,
    output_dir: Path = Paths.models,
):
    Paths.ensure_dirs()
    joblib.dump(estimator, output_dir / f"{name}_pipeline.joblib")
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")
    log.info("Saved model '%s' to %s", name, output_dir)
