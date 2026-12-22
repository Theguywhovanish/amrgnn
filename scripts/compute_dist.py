import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

FEAT_DIR = r"data\kpn\node_features"
OUT_DIST = r"data\kpn\stringdb_dist.csv"

# Load all features
files = [f for f in os.listdir(FEAT_DIR) if f.endswith(".pt")]
isolates = [f.replace(".pt", "") for f in files]

print(f"Loading {len(isolates)} tensors...")
tensors = []
for f in tqdm(files):
    tensors.append(torch.load(os.path.join(FEAT_DIR, f)))

X = torch.stack(tensors)  # (1667, 4747)

print("Computing pairwise Jaccard distances...")
# Jaccard distance = 1 - (intersection / union)
intersection = torch.mm(X, X.t())
row_sums = X.sum(dim=1).unsqueeze(1)
col_sums = X.sum(dim=1).unsqueeze(0)
union = row_sums + col_sums - intersection
# Add small epsilon to avoid div by zero
jaccard_sim = intersection / (union + 1e-8)
jaccard_dist = 1.0 - jaccard_sim

df_dist = pd.DataFrame(jaccard_dist.numpy(), index=isolates, columns=isolates)
df_dist.to_csv(OUT_DIST)
print(f"Saved distance matrix to {OUT_DIST}")
