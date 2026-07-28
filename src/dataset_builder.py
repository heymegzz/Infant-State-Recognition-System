"""Scan raw audio, extract features, build and cache the training dataset."""

import re
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from tqdm import tqdm

from .config import AudioConfig, FeatureConfig, Paths, LABELS
from .feature_extraction import extract_features
from .preprocessing import preprocess
from .utils import get_logger, timed

log = get_logger(__name__)

_AUG_RE = re.compile(r"^generated\d+_")


def _parse_group(filename: str) -> str:
    """Map augmented variants to the same group as their source recording."""
    return _AUG_RE.sub("", filename)


def discover_files(data_dir: Path = Paths.raw_data) -> List[Tuple[Path, str, str]]:
    """Walk dataset directories and return (path, label, group_id) tuples."""
    records = []
    for label_dir in sorted(data_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        if label not in LABELS:
            log.warning("Skipping unknown label directory: %s", label)
            continue
        for wav in sorted(label_dir.glob("*.wav")):
            records.append((wav, label, _parse_group(wav.name)))

    n_classes = len({r[1] for r in records})
    log.info("Discovered %d files across %d classes", len(records), n_classes)
    return records


@timed(logger=log)
def build_dataset(
    audio_cfg: AudioConfig = AudioConfig(),
    feat_cfg: FeatureConfig = FeatureConfig(),
    cache_path: Optional[Path] = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Build feature matrix from raw audio. Results are cached to CSV."""
    if cache_path is None:
        cache_path = Paths.processed / "features.csv"

    if cache_path.exists() and not force_rebuild:
        log.info("Loading cached features from %s", cache_path)
        return pd.read_csv(cache_path)

    Paths.ensure_dirs()
    files = discover_files()
    rows, failed = [], 0

    for wav_path, label, group in tqdm(files, desc="Extracting features"):
        try:
            y, sr = preprocess(wav_path, audio_cfg)
            feats = extract_features(y, sr, feat_cfg)
            feats["label"] = label
            feats["group"] = group
            feats["filename"] = wav_path.name
            rows.append(feats)
        except Exception as e:
            log.warning("Skipping %s: %s", wav_path.name, e)
            failed += 1

    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    log.info("Built dataset: %d samples, %d features (%d failures)",
             len(df), len(df.columns) - 3, failed)
    return df
