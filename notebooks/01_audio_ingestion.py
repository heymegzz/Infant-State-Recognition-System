# %% [markdown]
# # Week 1–2: Audio Ingestion & Signal Visualization
#
# Load raw `.wav` recordings, inspect sampling rates across the corpus,
# and visualize waveforms, mel spectrograms, and MFCC heatmaps.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import AudioConfig, Paths, FeatureConfig, LABELS
from src.preprocessing import load_audio, trim_silence, normalize, pad_or_truncate, preprocess
from src.dataset_builder import discover_files

# %% [markdown]
# ## 1.1 Dataset structure
#
# Audio files are organized by class label under `data/raw/Baby Cry Sence Dataset/`.

# %%
files = discover_files()
label_counts = pd.Series([lbl for _, lbl, _ in files]).value_counts().sort_index()
print(f"Total recordings: {len(files)}\n")
print(label_counts.to_string())

# %% [markdown]
# ## 1.2 Raw signal inspection
#
# Before any preprocessing we check native sample rates. The hungry class
# was originally recorded at 8 kHz while others are 44.1 kHz — a confound
# that disappears once we resample everything to a uniform 16 kHz.

# %%
# Check native sample rates across a sample of files
sr_map = {}
for wav, lbl, _ in files[::50]:  # every 50th file
    _, native_sr = librosa.load(str(wav), sr=None, duration=0.1)
    sr_map.setdefault(lbl, set()).add(native_sr)

for lbl in sorted(sr_map):
    print(f"  {lbl:12s} → native sr: {sr_map[lbl]}")

# %% [markdown]
# ## 1.3 Preprocessing pipeline
#
# Each file goes through: **load (16 kHz mono) → silence trim → peak normalize → pad/truncate (7s)**.

# %%
sample = next(Paths.raw_data.rglob("*.wav"))
cfg = AudioConfig()

y_raw, sr_raw = librosa.load(str(sample), sr=None)
y_proc, sr_proc = preprocess(sample, cfg)

print(f"File:   {sample.name}")
print(f"Label:  {sample.parent.name}")
print(f"Raw:    sr={sr_raw} Hz, {len(y_raw)/sr_raw:.2f}s ({len(y_raw)} samples)")
print(f"Processed: sr={sr_proc} Hz, {len(y_proc)/sr_proc:.2f}s ({len(y_proc)} samples)")

# %%
fig, axes = plt.subplots(2, 1, figsize=(12, 5))
librosa.display.waveshow(y_raw, sr=sr_raw, ax=axes[0], alpha=0.7)
axes[0].set_title(f"Raw — {sample.parent.name} (sr={sr_raw})")

librosa.display.waveshow(y_proc, sr=sr_proc, ax=axes[1], alpha=0.7, color="tab:orange")
axes[1].set_title(f"Preprocessed — 16 kHz, trimmed, normalized, 7s window")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 1.4 Spectrogram & MFCC visualization

# %%
fcfg = FeatureConfig()

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

# Waveform
librosa.display.waveshow(y_proc, sr=sr_proc, ax=axes[0], alpha=0.7)
axes[0].set_title("Waveform")

# Mel spectrogram
S = librosa.feature.melspectrogram(y=y_proc, sr=sr_proc, n_fft=fcfg.n_fft,
                                    hop_length=fcfg.hop_length, n_mels=fcfg.n_mels)
S_db = librosa.power_to_db(S, ref=np.max)
img1 = librosa.display.specshow(S_db, sr=sr_proc, hop_length=fcfg.hop_length,
                                 x_axis="time", y_axis="mel", ax=axes[1])
fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")
axes[1].set_title("Mel Spectrogram")

# MFCCs
mfcc = librosa.feature.mfcc(y=y_proc, sr=sr_proc, n_mfcc=fcfg.n_mfcc,
                              n_fft=fcfg.n_fft, hop_length=fcfg.hop_length)
img2 = librosa.display.specshow(mfcc, sr=sr_proc, hop_length=fcfg.hop_length,
                                 x_axis="time", ax=axes[2])
fig.colorbar(img2, ax=axes[2])
axes[2].set_title("MFCCs (13 coefficients)")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 1.5 Compare waveforms across classes

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 6))
axes = axes.flatten()

for i, label in enumerate(sorted(LABELS)):
    label_dir = Paths.raw_data / label
    wav = next(label_dir.glob("*.wav"))
    y_s, sr_s = preprocess(wav)
    librosa.display.waveshow(y_s, sr=sr_s, ax=axes[i], alpha=0.7)
    axes[i].set_title(label, fontsize=10)
    axes[i].set_ylim(-1, 1)

plt.suptitle("Preprocessed Waveforms — One Sample Per Class", fontsize=13)
plt.tight_layout()
plt.show()
