"""Visualization utilities for audio analysis and model evaluation."""

from pathlib import Path
from typing import Dict, List

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FeatureConfig, Paths

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
sns.set_palette("Set2")

_CFG = FeatureConfig()


def _savefig(fig: plt.Figure, name: str, out: Path = Paths.figures, suffix: str = ""):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}{suffix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Audio visualizations
# ---------------------------------------------------------------------------
def plot_class_distribution(labels: pd.Series, out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots()
    counts = labels.value_counts().sort_index()
    colors = sns.color_palette("Set2", len(counts))
    counts.plot.bar(ax=ax, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Infant State")
    ax.set_ylabel("Count")
    ax.bar_label(ax.containers[0])
    plt.xticks(rotation=45, ha="right")
    _savefig(fig, "class_distribution", out, suffix)


def plot_waveform(y: np.ndarray, sr: int, title: str = "Waveform",
                  out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots()
    librosa.display.waveshow(y, sr=sr, ax=ax, alpha=0.7)
    ax.set_title(title)
    _savefig(fig, f"waveform_{title.lower().replace(' ', '_')}", out, suffix)


def plot_spectrogram(y: np.ndarray, sr: int, title: str = "Spectrogram",
                     cfg: FeatureConfig = _CFG, out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots()
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=cfg.n_fft,
                                       hop_length=cfg.hop_length, n_mels=cfg.n_mels)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_db, sr=sr, hop_length=cfg.hop_length,
                                    x_axis="time", y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    _savefig(fig, f"spectrogram_{title.lower().replace(' ', '_')}", out, suffix)


def plot_mfcc(y: np.ndarray, sr: int, title: str = "MFCC",
              cfg: FeatureConfig = _CFG, out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots()
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=cfg.n_mfcc,
                                 n_fft=cfg.n_fft, hop_length=cfg.hop_length)
    img = librosa.display.specshow(mfcc, sr=sr, hop_length=cfg.hop_length,
                                    x_axis="time", ax=ax)
    fig.colorbar(img, ax=ax)
    ax.set_title(title)
    _savefig(fig, f"mfcc_{title.lower().replace(' ', '_')}", out, suffix)


# ---------------------------------------------------------------------------
# Model evaluation plots
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str = "Confusion Matrix",
                          normalized: bool = False, out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots(figsize=(10, 8))
    fmt = ".2f" if normalized else "d"
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax, linewidths=0.5)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    tag = "normalized" if normalized else "raw"
    _savefig(fig, f"cm_{tag}", out, suffix)


def plot_feature_importance(df: pd.DataFrame, top_n: int = 25,
                            out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots(figsize=(10, 8))
    top = df.head(top_n)
    palette = sns.color_palette("viridis", len(top))
    ax.barh(range(len(top)), top["importance"].values, color=palette)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values)
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    _savefig(fig, "feature_importance", out, suffix)


def plot_learning_curve(lc: Dict[str, np.ndarray], title: str = "Learning Curve",
                        out: Path = Paths.figures, suffix: str = ""):
    fig, ax = plt.subplots()
    s = lc["train_sizes"]

    ax.fill_between(s, lc["train_mean"] - lc["train_std"],
                    lc["train_mean"] + lc["train_std"], alpha=0.15, color="tab:blue")
    ax.fill_between(s, lc["val_mean"] - lc["val_std"],
                    lc["val_mean"] + lc["val_std"], alpha=0.15, color="tab:orange")
    ax.plot(s, lc["train_mean"], "o-", label="Train", color="tab:blue")
    ax.plot(s, lc["val_mean"], "o-", label="Validation", color="tab:orange")

    ax.set_title(title)
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("Macro F1")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    _savefig(fig, "learning_curve", out, suffix)


def plot_model_comparison(df: pd.DataFrame, out: Path = Paths.figures, suffix: str = ""):
    """Bar chart comparing models — extracts numeric values from '0.xxxx ± 0.xxxx' strings."""
    fig, ax = plt.subplots(figsize=(10, 5))
    models = df["model"].values
    x = np.arange(len(models))
    w = 0.25

    for i, (col, label) in enumerate([
        ("cv_f1_macro", "Macro F1"),
        ("cv_f1_weighted", "Weighted F1"),
        ("cv_accuracy", "Accuracy"),
    ]):
        vals = df[col].apply(lambda s: float(str(s).split("±")[0].strip())).values
        ax.bar(x + i * w, vals, w, label=label)

    ax.set_xticks(x + w)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison (Cross-Validated)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "model_comparison", out, suffix)
