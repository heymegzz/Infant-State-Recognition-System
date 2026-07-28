# %% [markdown]
# # Week 3–4: Acoustic Feature Extraction & Dataset Matrix
#
# Transform 2D audio frame matrices into a flat 1D vector using multi-moment
# aggregation, preserving temporal variance. Then process the entire corpus
# to build the final `features.csv` spreadsheet.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
import librosa

from src.config import AudioConfig, FeatureConfig, Paths
from src.preprocessing import preprocess
from src.feature_extraction import extract_features
from src.dataset_builder import build_dataset

# %% [markdown]
# ## 2.1 Multi-Moment Aggregation (Week 3)
#
# Audio features are naturally 2-dimensional (Feature × Time). To train classical
# models (like Random Forest), we need 1-dimensional vectors. Instead of just taking
# the `mean` across time (which destroys temporal structure), we extract multiple
# statistical moments: `mean, std, median, skew, kurtosis`.

# %%
sample = next(Paths.raw_data.rglob("*.wav"))
y, sr = preprocess(sample)

# Let's see the raw 2D shape of MFCCs first
fcfg = FeatureConfig()
mfcc_2d = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=fcfg.n_mfcc)
print(f"Raw MFCC 2D matrix shape: {mfcc_2d.shape}  (13 coefficients × {mfcc_2d.shape[1]} time frames)")

# %% [markdown]
# Now we apply our multi-moment aggregation logic inside `extract_features()`.

# %%
feats = extract_features(y, sr, fcfg)
print(f"Aggregated 1D feature vector length: {len(feats)}")

# Inspect the moments for the first MFCC coefficient
mfcc1_keys = [k for k in feats.keys() if k.startswith("mfcc_1_")]
print("\nMulti-moment features for MFCC coefficient 1:")
for k in mfcc1_keys:
    print(f"  {k:15s} : {feats[k]:.4f}")

# %% [markdown]
# ## 2.2 Building the Dataset Matrix (Week 4)
#
# We loop through all 512 raw `.wav` recordings, extract the ~180 multi-moment features
# for each file, and combine them into a single tabular DataFrame alongside their
# metadata (`label`, `group`, `filename`).

# %%
# This will load from cache if it exists, or build it from scratch
print("Loading / Building dataset...")
df = build_dataset(force_rebuild=False)

print(f"\nDataset shape: {df.shape}")
print(f"Features count: {len(df.columns) - 3}")

# Display a sample of the extracted matrix
df.head()
