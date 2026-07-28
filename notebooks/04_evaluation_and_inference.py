# %% [markdown]
# # Week 7–8: Model Evaluation & Inference Wrapper
#
# Generate diagnostic reports (confusion matrix, feature importance) and
# build a production-ready single-line inference function.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from src.config import Paths

# %% [markdown]
# ## 4.1 Detailed Diagnostic Reports (Week 7)
#
# The confusion matrices below are computed from **out-of-fold cross-validation
# predictions** (via `cross_val_predict` with `StratifiedGroupKFold`), so they
# reflect true generalization performance — not training-set accuracy.

# %%
fig_dir = Paths.figures

# Display pre-generated Confusion Matrix & Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

cm_img = Image.open(fig_dir / "cm_normalized.png")
axes[0].imshow(cm_img)
axes[0].axis("off")
axes[0].set_title("Normalized Confusion Matrix (Out-of-Fold CV)")

fi_img = Image.open(fig_dir / "feature_importance.png")
axes[1].imshow(fi_img)
axes[1].axis("off")
axes[1].set_title("Feature Importance")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Learning Curves
#
# The learning curve shows if the model benefits from more data. Large gaps
# between training and validation scores indicate overfitting (common with
# Random Forests on small datasets).

# %%
lc_img = Image.open(fig_dir / "learning_curve.png")
plt.figure(figsize=(8, 6))
plt.imshow(lc_img)
plt.axis("off")
plt.show()

# %% [markdown]
# ## 4.2 Building the Inference Wrapper (Week 8)
#
# The final deliverable is a self-contained wrapper. It loads the `joblib` model,
# the `LabelEncoder`, and the exact ordered `feature_names` to ensure the incoming
# data is perfectly aligned before predicting.

# %%
from src.predict import predict

# We'll test on a random sample from the raw dataset
test_file = next(Paths.raw_data.rglob("*.wav"))
print(f"Testing on: {test_file.name}")
print(f"True label: {test_file.parent.name}\n")

# Single-line inference!
result = predict(str(test_file))

print(f"Predicted:  {result['label']}")
print(f"Confidence: {result['confidence']:.4f}")
print(f"\nPer-class probabilities:")
for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
    bar = "█" * int(prob * 40)
    print(f"  {cls:12s} {prob:.4f} {bar}")
