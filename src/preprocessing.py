"""Audio loading and preprocessing pipeline."""

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np

from .config import AudioConfig
from .utils import get_logger

log = get_logger(__name__)

_DEFAULT = AudioConfig()


def load_audio(path: Path, cfg: AudioConfig = _DEFAULT) -> Tuple[np.ndarray, int]:
    """Load wav, resample to target SR, force mono."""
    try:
        y, sr = librosa.load(str(path), sr=cfg.sr, mono=cfg.mono)
    except Exception as e:
        log.warning("Failed to load %s: %s", path.name, e)
        raise
    return y, sr


def trim_silence(y: np.ndarray, top_db: int = _DEFAULT.top_db) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed


def normalize(y: np.ndarray) -> np.ndarray:
    """Peak-normalize to [-1, 1]."""
    peak = np.max(np.abs(y))
    return y / peak if peak > 0 else y


def pad_or_truncate(y: np.ndarray, sr: int, duration_sec: float = _DEFAULT.duration_sec) -> np.ndarray:
    target_len = int(sr * duration_sec)
    if len(y) > target_len:
        return y[:target_len]
    if len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)), mode="constant")
    return y


def preprocess(path: Path, cfg: AudioConfig = _DEFAULT) -> Tuple[np.ndarray, int]:
    """Full chain: load → trim → normalize → fix length."""
    y, sr = load_audio(path, cfg)
    y = trim_silence(y, cfg.top_db)
    y = normalize(y)
    y = pad_or_truncate(y, sr, cfg.duration_sec)
    return y, sr
