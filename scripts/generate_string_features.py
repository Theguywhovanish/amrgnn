import os
import pandas as pd
import glob
import torch
import numpy as np
from tqdm import tqdm

MAPPING_DIR = r"Kp_mapping_stringdb\all_mapping_stringproteinid"
OUT_FEATS_DIR = r"data\kpn\node_features"
OUT_ADJ_1 = r"data\kpn\dummy_adj_1.csv"
OUT_ADJ_2 = r"data\kpn\dummy_adj_2.csv"

os.makedirs(OUT_FEATS_DIR, exist_ok=True)

tsv_files = glob.glob(os.path.join(MAPPING_DIR, "*_string_mapping_local.tsv"))
print(f"Found {len(tsv_files)} mapping files.")

# Pass 1: find all unique stringIds
unique_ids = set()
for f in tqdm(tsv_files, desc="Pass 1"):
    df = pd.read_csv(f, sep='\t', header=0, usecols=['stringId'])
    unique_ids.update(df['stringId'].dropna().unique())

unique_ids = sorted(list(unique_ids))
print(f"Found {len(unique_ids)} unique STRING IDs.")
id_to_idx = {sid: i for i, sid in enumerate(unique_ids)}

# Pass 2: generate feature tensors
isolates = []
for f in tqdm(tsv_files, desc="Pass 2"):
    isolate_id = os.path.basename(f).replace("_string_mapping_local.tsv", "")
    isolates.append(isolate_id)
    df = pd.read_csv(f, sep='\t', header=0, usecols=['stringId'])
    
    vec = torch.zeros(len(unique_ids), dtype=torch.float32)
    sids = df['stringId'].dropna().unique()
    indices = [id_to_idx[sid] for sid in sids]
    if indices:
        vec[indices] = 1.0
        
    torch.save(vec, os.path.join(OUT_FEATS_DIR, f"{isolate_id}.pt"))

print("Saved feature tensors.")

# Generate dummy distance matrices
df_adj = pd.DataFrame(np.zeros((len(isolates), len(isolates)), dtype=int), index=isolates, columns=isolates)
df_adj.to_csv(OUT_ADJ_1)
df_adj.to_csv(OUT_ADJ_2)
print("Saved dummy adjacency matrices.")
