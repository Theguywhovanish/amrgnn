import pandas as pd
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

df = pd.read_csv("Dataset/Dataset/data_map.csv")
gen = df[df["Antibiotic"].str.lower() == "gentamicin"].copy()

def mic_to_binary(mic, bp=16.0):
    if pd.isna(mic): return None
    try: val = float(mic)
    except: return None
    return int(val >= bp)

gen["RS"] = gen["Predicted MIC"].apply(mic_to_binary)
gen_clean = gen.dropna(subset=["RS"])
labels = gen_clean.groupby("PATRIC ID")["RS"].first().reset_index()
labels = labels.rename(columns={"PATRIC ID": "id", "RS": "gentamicin"})
labels["id"] = labels["id"].astype(str)
print("Distribution:", labels["gentamicin"].value_counts().to_dict())
labels.to_csv("data/kpn/ast_labels_gentamicin.csv", index=False)

ids = labels["id"].tolist()
train_ids, temp_ids, _, _ = train_test_split(
    ids, labels["gentamicin"], test_size=0.36, stratify=labels["gentamicin"], random_state=42)
val_ids, test_ids = train_test_split(
    temp_ids, test_size=0.5555, stratify=labels.loc[labels["id"].isin(temp_ids), "gentamicin"], random_state=42)

out_dir = "data/kpn/gentamicin"
Path(out_dir).mkdir(parents=True, exist_ok=True)
for name, id_list in [("whole", ids), ("train", train_ids), ("val", val_ids), ("predict", test_ids)]:
    with open(os.path.join(out_dir, f"{name}.ids"), "w") as f:
        f.write("\n".join(str(x) for x in id_list))
print("Splits regenerated! Train/Val/Test:", len(train_ids), len(val_ids), len(test_ids))
