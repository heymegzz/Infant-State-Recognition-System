# %% [markdown]
# # Week 5–6: Handling Class Imbalances & Model Training
#
# Train and compare classifiers (Random Forest, SVM, XGBoost) using
# Stratified Group K-Fold cross-validation and balanced class weights.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
import numpy as np

from src.config import Paths
from src.dataset_builder import build_dataset
from src.train import prepare_data, tune_and_train

# %% [markdown]
# ## 3.1 Data Preparation
#
# We load the cached feature matrix from Week 4 and split it into:
# - `X`: Feature matrix (1D rows)
# - `y`: Target labels (encoded)
# - `groups`: Filename hashes used to keep augmented audio together during cross-validation

# %%
df = build_dataset()
X, y_enc, groups, feat_names, le = prepare_data(df)

print(f"X shape: {X.shape}")
print(f"y shape: {y_enc.shape}")
print(f"Classes: {le.classes_}")

# %% [markdown]
# ## 3.2 Handling Class Imbalances (Week 5)
#
# The dataset has extreme imbalance (Hungry: 382 vs Cold_Hot: 7).
# We handle this using two techniques:
# 1. `class_weight='balanced'` in Random Forest and SVM, which adjusts the cost
#    function inversely proportional to class frequencies. (For XGBoost, we compute
#    and pass `sample_weight` manually per CV fold).
# 2. `StratifiedGroupKFold` during hyperparameter search, ensuring every split
#    contains a proportional representation of the rare classes.

# %%
from collections import Counter
print("Class distribution in training set:")
for idx, count in Counter(y_enc).most_common():
    print(f"  {le.inverse_transform([idx])[0]:12s}: {count}")

# %% [markdown]
# ## 3.3 Model Training & Comparison (Week 6)
#
# We use `RandomizedSearchCV` to tune:
# - **Random Forest**: Ensemble decision trees (robust to non-linearities)
# - **SVM**: Distance-based with RBF kernel (finds margin hyperplanes)
# - **XGBoost**: Gradient boosting (iterative error correction)
#
# *Note: The full training sweep takes a few minutes. If you want to run it live,*
# *uncomment the cell below. Otherwise, we'll load the pre-computed comparison CSV.*

# %%
# Uncomment to trigger a live re-training sweep:
# from src.config import TrainConfig
# live_cfg = TrainConfig(n_iter_search=10) # reduced for speed
# results = tune_and_train(X, y_enc, groups, cfg=live_cfg)
# print("Live Training Complete!")

# %% [markdown]
# ### Pre-computed Results

# %%
comparison = pd.read_csv(Paths.reports / "model_comparison.csv")
print("Model Comparison (Stratified 5-Fold CV):")
print(comparison.to_string(index=False))

# %% [markdown]
# Because of the severe imbalance, we evaluate using **Macro F1** (which treats all
# classes equally regardless of support size) rather than plain Accuracy (which would
# be artificially high just by predicting "hungry" every time).
