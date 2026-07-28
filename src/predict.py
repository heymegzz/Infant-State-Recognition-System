"""Inference pipeline — single-file prediction from .wav to label + confidence."""

from pathlib import Path
from typing import Dict, Union

import joblib
import numpy as np

from .config import AudioConfig, FeatureConfig, Paths
from .feature_extraction import extract_features
from .preprocessing import preprocess
from .utils import get_logger

log = get_logger(__name__)


class InferenceEngine:
    """Loads a trained pipeline and runs end-to-end prediction."""

    def __init__(
        self,
        model_name: str = "random_forest",
        model_dir: Path = Paths.models,
        audio_cfg: AudioConfig = AudioConfig(),
        feat_cfg: FeatureConfig = FeatureConfig(),
    ):
        model_path = model_dir / f"{model_name}_pipeline.joblib"
        le_path = model_dir / "label_encoder.joblib"
        fn_path = model_dir / "feature_names.joblib"

        for p in [model_path, le_path, fn_path]:
            if not p.exists():
                raise FileNotFoundError(f"Missing artifact: {p}")

        self.pipeline = joblib.load(model_path)
        self.le = joblib.load(le_path)
        self.feature_names = joblib.load(fn_path)
        self.audio_cfg = audio_cfg
        self.feat_cfg = feat_cfg
        log.info("Loaded model: %s (%d features)", model_name, len(self.feature_names))

    def __call__(self, wav_path: Union[str, Path]) -> Dict:
        return self.predict(wav_path)

    def predict(self, wav_path: Union[str, Path]) -> Dict:
        wav_path = Path(wav_path)
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio not found: {wav_path}")

        y, sr = preprocess(wav_path, self.audio_cfg)
        feats = extract_features(y, sr, self.feat_cfg)

        # Explicit named alignment — never rely on dict insertion order
        missing = set(self.feature_names) - set(feats)
        if missing:
            raise ValueError(f"Extracted features missing expected columns: {missing}")
        X = np.array([[feats[name] for name in self.feature_names]], dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        pred_idx = self.pipeline.predict(X)[0]
        label = self.le.inverse_transform([pred_idx])[0]

        result: Dict = {"label": label, "confidence": None, "probabilities": {}}

        if hasattr(self.pipeline, "predict_proba"):
            proba = self.pipeline.predict_proba(X)[0]
            result["confidence"] = round(float(proba.max()), 4)
            result["probabilities"] = {
                self.le.inverse_transform([i])[0]: round(float(p), 4)
                for i, p in enumerate(proba)
            }

        return result


def predict(wav_path: Union[str, Path], model_name: str = "random_forest") -> Dict:
    """Convenience function: predict('sample.wav') → {label, confidence, probabilities}."""
    return InferenceEngine(model_name=model_name).predict(wav_path)
