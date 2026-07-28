"""Project configuration — single source of truth for all parameters."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AudioConfig:
    sr: int = 16000
    duration_sec: float = 7.0
    mono: bool = True
    top_db: int = 30
    band_limit_hz: Optional[int] = None  # low-pass cutoff; set to 4000 to remove bandwidth confound


@dataclass(frozen=True)
class FeatureConfig:
    n_mfcc: int = 13
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    n_chroma: int = 12
    mfcc_moments: Tuple[str, ...] = ("mean", "std", "median", "skew", "kurtosis")
    default_moments: Tuple[str, ...] = ("mean", "std")


@dataclass(frozen=True)
class TrainConfig:
    n_splits: int = 5
    seed: int = 42
    n_iter_search: int = 50
    scoring: str = "f1_macro"


class Paths:
    raw_data = ROOT / "data" / "raw" / "Baby Cry Sence Dataset"
    processed = ROOT / "data" / "processed"
    models = ROOT / "models"
    figures = ROOT / "figures"
    reports = ROOT / "reports"

    @classmethod
    def ensure_dirs(cls):
        for p in [cls.processed, cls.models, cls.figures, cls.reports]:
            p.mkdir(parents=True, exist_ok=True)


LABELS: List[str] = sorted([
    "belly_pain", "burping", "cold_hot", "discomfort",
    "hungry", "lonely", "scared", "tired",
])

LABEL_TO_IDX: Dict[str, int] = {label: i for i, label in enumerate(LABELS)}
IDX_TO_LABEL: Dict[int, str] = {i: label for label, i in LABEL_TO_IDX.items()}
