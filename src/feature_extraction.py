"""Acoustic feature extraction with multi-moment aggregation."""

from typing import Dict, Tuple

import librosa
import numpy as np
from scipy.stats import skew, kurtosis

from .config import FeatureConfig
from .utils import get_logger

log = get_logger(__name__)

_DEFAULT = FeatureConfig()

# Map moment name → callable (avoids repeated if/elif chains)
_MOMENT_FN = {
    "mean": np.mean,
    "std": np.std,
    "median": np.median,
    "skew": lambda x: float(skew(x)),
    "kurtosis": lambda x: float(kurtosis(x)),
}


def _aggregate(matrix: np.ndarray, name: str, moments: Tuple[str, ...]) -> Dict[str, float]:
    """Collapse a (n_bands, n_frames) matrix into a flat feature dict."""
    results = {}
    n_bands = matrix.shape[0]
    for i in range(n_bands):
        prefix = f"{name}_{i}" if n_bands > 1 else name
        row = matrix[i]
        for m in moments:
            results[f"{prefix}_{m}"] = float(_MOMENT_FN[m](row))
    return results


def extract_features(y: np.ndarray, sr: int, cfg: FeatureConfig = _DEFAULT) -> Dict[str, float]:
    """Extract full acoustic feature vector from a preprocessed signal.

    Returns ~180 features covering timbral, spectral, rhythmic, and harmonic
    characteristics of the input audio.
    """
    kw = dict(n_fft=cfg.n_fft, hop_length=cfg.hop_length)
    features: Dict[str, float] = {}

    # MFCCs + deltas — timbral / vocal tract shape
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc, **kw)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features.update(_aggregate(mfcc, "mfcc", cfg.mfcc_moments))
    features.update(_aggregate(delta, "dmfcc", cfg.default_moments))
    features.update(_aggregate(delta2, "ddmfcc", cfg.default_moments))

    # Spectral shape descriptors
    spectral = {
        "spec_centroid": librosa.feature.spectral_centroid(y=y, sr=sr, **kw),
        "spec_bw": librosa.feature.spectral_bandwidth(y=y, sr=sr, **kw),
        "spec_rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr, **kw),
        "spec_flatness": librosa.feature.spectral_flatness(y=y, **kw),
    }
    for name, feat in spectral.items():
        features.update(_aggregate(feat, name, cfg.default_moments))

    features.update(_aggregate(
        librosa.feature.spectral_contrast(y=y, sr=sr, **kw),
        "spec_contrast", cfg.default_moments,
    ))

    # Rhythm / energy
    features.update(_aggregate(
        librosa.feature.zero_crossing_rate(y, hop_length=cfg.hop_length),
        "zcr", cfg.default_moments,
    ))
    features.update(_aggregate(
        librosa.feature.rms(y=y, hop_length=cfg.hop_length),
        "rms", cfg.default_moments,
    ))

    # Harmonic / tonal
    features.update(_aggregate(
        librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=cfg.n_chroma, **kw),
        "chroma", cfg.default_moments,
    ))
    features.update(_aggregate(
        librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr),
        "tonnetz", cfg.default_moments,
    ))

    return features
