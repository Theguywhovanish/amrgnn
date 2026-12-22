"""Joint AMR-GNN + antibiotic-SMILES classifier.

This is a deliberately small multimodal pilot: the shared genomic branch uses
the existing Ceftriaxone unitig representation and SNP/FCGR graphs, while a
character-level SMILES CNN encodes the antibiotic.  Samples are isolate-drug
pairs and the isolate split is shared across antibiotics.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split

if __package__:
    from .train_combined_rs_pilot import Genomic, normalized_adjacency
    from .train_string_rs_exploratory import metrics, sha
else:
    from train_combined_rs_pilot import Genomic, normalized_adjacency
    from train_string_rs_exploratory import metrics, sha

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "Ceftriaxone": ROOT / "data/labels.csv",
    "Ciprofloxacin": ROOT / "data/labels_Ciprofloxacin.csv",
    "Gentamicin": ROOT / "data/labels_Gentamicin.csv",
    "Meropenem": ROOT / "data/labels_Meropenem.csv",
    "Tetracycline": ROOT / "data/labels_Tetracycline.csv",
    "Tobramycin": ROOT / "data/labels_Tobramycin.csv",
}


class SmilesEncoder(nn.Module):
    def __init__(self, vocab_size: int, width: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 24, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(24, 48, 3, padding=1), nn.ReLU(),
            nn.Conv1d(48, width, 5, padding=2), nn.ReLU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        return self.pool(self.conv(x)).squeeze(-1)


class JointSmilesAMR(nn.Module):
    def __init__(self, unitig_features, graphs, vocab_size):
        super().__init__()
        self.genomic = Genomic(unitig_features, 32)
        self.smiles = SmilesEncoder(vocab_size, 32)
        self.head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(32, 1),
        )

    def forward(self, unitigs, graphs, node_index, drug_tokens):
        genome = self.genomic(unitigs, graphs)[node_index]
        drug = self.smiles(drug_tokens)
        return self.head(torch.cat([genome, drug], dim=1)).flatten()


def load_smiles(drugs):
    table = pd.read_csv(ROOT / "drug_smiles/antibiotic_smiles_20_drugs.csv")
    aliases = {
        "Cefuroxime": "Cefuroxime sodium",
        "Piperacillin": "Piperacillin/Tazobactam",
        "Trimethoprim": "Trimethoprim/Sulfamethoxazole",
    }
    norm = {str(x).lower().replace(" ", ""): x for x in table.antibiotic}
    values = {}
    for drug in drugs:
        key = aliases.get(drug, drug).lower().replace(" ", "")
        match = next((i for i in table.index if str(table.loc[i, "antibiotic"]).lower().replace(" ", "") == key), None)
        if match is None:
            raise KeyError(f"No SMILES entry for {drug}")
        values[drug] = str(table.loc[match, "smiles"])
    chars = sorted(set("".join(values.values())))
    vocab = {"<pad>": 0, "<unk>": 1}
    vocab.update({c: i + 2 for i, c in enumerate(chars)})
    max_len = max(map(len, values.values()))
    encoded = {}
    for drug, text in values.items():
        row = [vocab.get(c, 1) for c in text][:max_len]
        encoded[drug] = row + [0] * (max_len - len(row))
    return encoded, vocab


def make_split(ids, labels_by_drug, seed):
    # Stratify by the mean observed resistance rate so the rare susceptible
    # class is represented in every isolate-level partition.
    rates = np.array([np.mean([labels_by_drug[d].get(i, np.nan) for d in labels_by_drug if i in labels_by_drug[d]]) for i in ids])
    bins = np.digitize(rates, [-np.inf, 0.25, 0.75, np.inf])
    try:
        train, rest = train_test_split(ids, test_size=0.2, random_state=seed, stratify=bins)
        rest_bins = bins[[ids.index(x) for x in rest]]
        val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest_bins)
    except ValueError:
        train, rest = train_test_split(ids, test_size=0.2, random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return set(train), set(val), set(test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="experiments/joint_smiles_pilot")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    drugs = list(LABELS)
    smiles, vocab = load_smiles(drugs)
    labels = {d: pd.read_csv(p, dtype={"id": str}).set_index("id")[d].dropna().astype(int).to_dict() for d, p in LABELS.items()}
    ids = sorted(set.intersection(*(set(x) for x in labels.values())))
    train_ids, val_ids, test_ids = make_split(ids, labels, 222)
    all_ids = sorted(train_ids | val_ids | test_ids)
    idx = {x: i for i, x in enumerate(all_ids)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU expected for the training run")
    torch.set_num_threads(4)
    seed = 222
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    feature_dir = ROOT / "data/node_features"
    unitigs = torch.stack([torch.load(feature_dir / f"{i}.pt", weights_only=True).float().flatten() for i in all_ids]).to(device)
    graph_frames = []
    for name in ["snps_adj_matrix_573.csv", "fcgr_adj_matrix_573.csv"]:
        frame = pd.read_csv(ROOT / "data/edge_matrices" / name, index_col=0, dtype=str)
        frame.index = frame.index.astype(str)
        graph_frames.append(normalized_adjacency(frame.loc[all_ids, all_ids].to_numpy()).to(device))
    sample_ids, sample_drugs, sample_y = [], [], []
    for drug in drugs:
        for isolate in all_ids:
            if isolate in labels[drug]:
                sample_ids.append(isolate); sample_drugs.append(drug); sample_y.append(labels[drug][isolate])
    sample_node = torch.tensor([idx[x] for x in sample_ids], device=device)
    drug_index = {d: i for i, d in enumerate(drugs)}
    sample_drug_index = torch.tensor([drug_index[d] for d in sample_drugs], dtype=torch.long, device=device)
    drug_tokens = torch.tensor([smiles[d] for d in sample_drugs], dtype=torch.long, device=device)
    y = torch.tensor(sample_y, dtype=torch.float32, device=device)
    split = np.array([0 if x in train_ids else 1 if x in val_ids else 2 for x in sample_ids])
    train, val, test = [torch.tensor(np.where(split == k)[0], device=device) for k in range(3)]
    # A single global class weight lets the largest/most imbalanced drug
    # dominate the joint objective.  Weight each antibiotic separately.
    drug_pos_weight = torch.ones(len(drugs), device=device)
    for drug, di in drug_index.items():
        m = (sample_drug_index[train] == di)
        drug_pos_weight[di] = (y[train][m] == 0).sum() / (y[train][m] == 1).sum()
    model = JointSmilesAMR(unitigs.shape[1], graph_frames, len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    max_epochs = 2 if args.smoke else args.epochs
    best, best_state, stale, history = float("inf"), None, 0, []
    started = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        logits = model(unitigs, graph_frames, sample_node[train], drug_tokens[train])
        raw_loss = nn.functional.binary_cross_entropy_with_logits(logits, y[train], reduction="none")
        weights = torch.where(y[train] == 1, drug_pos_weight[sample_drug_index[train]], torch.ones_like(y[train]))
        loss = (raw_loss * weights).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(unitigs, graph_frames, sample_node[val], drug_tokens[val])
            val_raw = nn.functional.binary_cross_entropy_with_logits(val_logits, y[val], reduction="none")
            val_weights = torch.where(y[val] == 1, drug_pos_weight[sample_drug_index[val]], torch.ones_like(y[val]))
            val_loss = float((val_raw * val_weights).mean())
        history.append(dict(epoch=epoch, train_loss=float(loss), validation_loss=val_loss, seconds=time.monotonic() - started))
        if val_loss < best:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        (out / "progress.json").write_text(json.dumps(dict(status="running", epoch=epoch, max_epochs=max_epochs, elapsed_seconds=time.monotonic() - started), indent=2))
        if epoch == 1 or epoch % 5 == 0: print("epoch", epoch, "train", round(float(loss), 4), "val", round(val_loss, 4), flush=True)
        if not args.smoke and stale >= 15: break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(unitigs, graph_frames, sample_node[test], drug_tokens[test])).cpu().numpy()
    truth = y[test].cpu().numpy(); test_drugs = np.array(sample_drugs)[test.cpu().numpy()]
    records = []
    for drug in drugs:
        mask = test_drugs == drug
        if mask.sum() and len(np.unique(truth[mask])) == 2:
            records.append(dict(antibiotic=drug, model="joint_genomic_smiles", **metrics(truth[mask], probs[mask])))
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(dict(isolate_id=np.array(sample_ids)[test.cpu().numpy()], antibiotic=test_drugs, label=truth.astype(int), probability=probs)).to_csv(out / "test_predictions.csv", index=False)
    torch.save(best_state, out / "best.pt")
    manifest = dict(status="smoke_complete" if args.smoke else "complete", model="shared AMR-GNN genomic branch + character CNN SMILES branch", drugs=drugs, isolates=len(all_ids), pairs=len(sample_ids), split_sizes=dict(train=int(len(train)), validation=int(len(val)), test=int(len(test))), unitig_features=int(unitigs.shape[1]), smiles_vocab=len(vocab), epochs=len(history), best_validation_loss=best, elapsed_seconds=time.monotonic() - started, label_sha256={d: sha(p) for d, p in LABELS.items()})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)); (out / "history.json").write_text(json.dumps(history, indent=2)); (out / "progress.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
