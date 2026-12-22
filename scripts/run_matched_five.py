"""Paired, per-drug laboratory R/S evaluation on the saved ten outer folds."""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .experiment_history import History
    from .model_names import save_named_summary
    from .train_combined_amr_pilot import accepted, encode, fit_vocabulary
    from .train_combined_rs_pilot import Genomic, normalized_adjacency
    from .train_joint_smiles import load_smiles, SmilesEncoder
    from .train_string_rs_exploratory import metrics
else:
    from experiment_history import History
    from model_names import save_named_summary
    from train_combined_amr_pilot import accepted, encode, fit_vocabulary
    from train_combined_rs_pilot import Genomic, normalized_adjacency
    from train_joint_smiles import load_smiles, SmilesEncoder
    from train_string_rs_exploratory import metrics

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = EXP / "matched_five_lab_10fold"
MODELS = {
    "AMRGNN": (False, False, False),
    "AMRGNN+AMRFinder": (True, False, False),
    "AMRGNN+AMRFinder+ESM2": (True, True, False),
    "AMRGNN+AMRFinder+ESM2+SMILES": (True, True, True),
    "AMRGNN+AMRFinder+SMILES": (True, False, True),
}


class Classifier(nn.Module):
    """All variants start with identical backbone, projection and fusion weights."""
    def __init__(self, width, genes, proteins, vocab):
        super().__init__()
        self.genomic = Genomic(width, 32)
        self.amr = nn.Sequential(nn.Linear(genes, 32), nn.ReLU(), nn.Dropout(.2))
        self.esm = nn.Sequential(nn.LayerNorm(proteins), nn.Linear(proteins, 32),
                                 nn.ReLU(), nn.Dropout(.2))
        self.drug = SmilesEncoder(vocab, 32)
        self.gates = nn.Sequential(nn.Linear(128, 4), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 48), nn.ReLU(),
                                  nn.Dropout(.25), nn.Linear(48, 1))

    def forward(self, inputs, enabled):
        return self.head(self.fused_features(inputs, enabled)).flatten()

    def fused_features(self, inputs, enabled):
        x, graphs, genes, proteins, tokens = inputs
        genome = self.genomic(x, graphs)
        zero = torch.zeros_like(genome)
        parts = [genome, self.amr(genes) if enabled[0] else zero,
                 self.esm(proteins) if enabled[1] else zero,
                 self.drug(tokens).expand_as(genome) if enabled[2] else zero]
        joined = torch.cat(parts, dim=1)
        return joined * self.gates(joined).repeat_interleave(32, dim=1)


def load_graphs():
    graphs = []
    for prefix in ("snps", "fcgr"):
        path = ROOT / f"data/edge_matrices/{prefix}_adj_matrix_573.csv"
        frame = pd.read_csv(path, dtype=str)
        frame = frame.set_index(frame.columns[0])
        frame = frame.astype(np.float32)
        raw = frame.to_numpy()
        assert frame.index.is_unique and frame.index.tolist() == frame.columns.tolist()
        assert np.array_equal(raw, raw.T) and np.isin(raw, [0, 1]).all()
        assert 0 < raw.sum() < raw.size
        graphs.append(frame)
    return graphs


def read_calls():
    table = pd.read_csv(EXP / "gene_string_full/processing_status.tsv", sep="\t", dtype=str)
    calls = {}
    for row in table.itertuples():
        path = ROOT / row.folder.replace("\\", "/").removeprefix("/work/") / "gene_calls.tsv"
        assert row.status == "success" and row.isolate_id not in calls
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert all(r["isolate_id"] == row.isolate_id for r in rows)
        calls[row.isolate_id] = {r["canonical_gene_id"] for r in rows
                                 if accepted(r) and r["detection_method"].startswith("AMRFinder")}
    return calls


def folds():
    plans = []
    sources = [("laboratory_10fold_three_models", "bvbrc_rs_audit_2026-10-28/candidate_labels", "bvbrc"),
               ("laboratory_10fold_remaining_patric_10", "patric_remaining_labels_2026-11-13", "patric")]
    for source, label_folder, suffix in sources:
        base = EXP / source / "selection"
        for drug_dir in sorted((base / "split_01").iterdir()):
            if not drug_dir.is_dir():
                continue
            drug = drug_dir.name
            label_path = EXP / label_folder / f"labels_{drug}_{suffix}_laboratory.csv"
            labels = pd.read_csv(label_path, dtype={"id": str}).set_index("id")[drug]
            assert labels.index.is_unique and set(labels) == {0, 1}
            tests = []
            for fold in range(1, 11):
                folder = base / f"split_{fold:02d}" / drug
                split = json.loads((folder / "split.json").read_text())
                ids = sum((split[k] for k in ("train", "validation", "test")), [])
                assert len(ids) == len(set(ids)) and set(ids) == set(labels.index), (drug, fold)
                pheno = pd.read_csv(folder / "training.pheno", sep="\t", dtype={"samples": str}).set_index("samples").phenotype
                assert set(pheno.index) == set(split["train"]) and np.array_equal(pheno, labels.loc[pheno.index])
                assert all(set(labels.loc[split[k]]) == {0, 1} for k in ("train","validation","test"))
                rows = pd.read_csv(folder / "selected_unitigs.tsv", sep="\t").variant.to_numpy(np.int64)
                assert len(rows) == json.loads((folder / "complete.json").read_text())["selected"] > 0
                tests.extend(split["test"])
                plans.append((fold, drug, split, ids, labels.loc[ids].to_numpy(), rows))
            assert sorted(tests) == sorted(labels.index)
    assert len(plans) == 180
    return sorted(plans, key=lambda p: (p[0], p[1] != "Ceftriaxone", p[1]))


def fit(model, inputs, enabled, y, partitions, *, history=None):
    tr, va, te = partitions
    weights = len(y[tr]) / (2 * torch.bincount(y[tr].long()).float())
    def loss(logits, part):
        return nn.functional.binary_cross_entropy_with_logits(logits[part], y[part],
                                                               weight=weights[y[part].long()])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    best = float("inf")
    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = loss(model(inputs, enabled), tr)
        train_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(inputs, enabled)
            score = loss(val_logits, va).item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, y=y[va], probability=val_logits[va].sigmoid(),
                           val_loss=score, best_epoch=best_epoch)
        if epoch - best_epoch >= 15:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        probabilities = model(inputs, enabled)[te].sigmoid().cpu().numpy()
    return probabilities, best_epoch


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans = folds()
    graphs = load_graphs()
    encoded, vocab = load_smiles(sorted({p[1] for p in plans}))
    matrix = EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    col = {s:i for i,s in enumerate(meta["isolates"])}
    protein_dir = EXP / "esm2_amr_embeddings"
    order = json.loads((protein_dir / "isolate_order.json").read_text())
    protein = torch.load(protein_dir / "embeddings.pt", weights_only=True, map_location="cpu")
    assert len(order) == len(set(order)) == len(protein) and torch.isfinite(protein).all()
    protein_col = {s:i for i,s in enumerate(order)}
    calls = read_calls()
    OUT.mkdir(exist_ok=True)
    print(f"Validated {len(plans)} folds, {len(MODELS)} variants, device={device}", flush=True)
    records = []
    for fold, drug, split, ids, truth, rows in plans:
        assert rows.min() >= 0 and rows.max() < packed.shape[0]
        cols = np.array([col[s] for s in ids])
        bits = (packed[rows[:,None],cols//8] >> (cols%8)) & 1
        vocabulary = fit_vocabulary(calls, split["train"])
        assert vocabulary
        y = torch.tensor(truth, dtype=torch.float32, device=device)
        bounds = np.cumsum([0, len(split["train"]), len(split["validation"]), len(split["test"])])
        parts = [slice(int(a),int(b)) for a,b in zip(bounds,bounds[1:])]
        inputs = (torch.tensor(bits.T.copy(), dtype=torch.float32, device=device),
                  [normalized_adjacency(g.loc[ids,ids].to_numpy()).to(device) for g in graphs],
                  torch.from_numpy(encode(calls, ids, vocabulary)).float().to(device),
                  protein[[protein_col[s] for s in ids]].to(device),
                  torch.tensor(encoded[drug], device=device).long().reshape(1,-1))
        for name, enabled in MODELS.items():
            folder = OUT / f"fold_{fold:02d}" / drug / name
            folder.mkdir(parents=True, exist_ok=True)
            result = folder / "metrics.json"
            if not result.exists():
                torch.manual_seed(422 + fold)
                model = Classifier(len(rows),len(vocabulary),protein.shape[1],len(vocab)).to(device)
                probs, epoch = fit(model, inputs, enabled, y, parts,
                                   history=History(OUT, name, fold, drug))
                score = metrics(truth[parts[2]], probs)
                record = dict(antibiotic=drug,fold=fold,model=name,best_epoch=epoch,
                              vme=1-score["resistant_recall"],me=1-score["specificity"],**score)
                torch.save(model.state_dict(), folder / "best.pt")
                pd.DataFrame(dict(id=split["test"], label=truth[parts[2]], probability=probs)).to_csv(folder / "predictions.csv",index=False)
                tmp = folder / "metrics.tmp"
                tmp.write_text(json.dumps(record,indent=2))
                tmp.replace(result)
                print(f"{fold} {drug} {name} AUROC={score['auroc']:.4f}",flush=True)
            records.append(json.loads(result.read_text()))
        frame = pd.DataFrame(records)
        frame.to_csv(OUT / "fold_metrics.csv",index=False)
    frame.groupby(["antibiotic","model"])[["auroc","balanced_accuracy","resistant_f1","mcc","vme","me"]].agg(["mean","std"]).to_csv(OUT / "summary.csv")
    metrics = ["auroc", "pr_auc_ap", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
    save_named_summary(frame.groupby("model")[metrics].mean(), OUT)
    print(f"Completed all {len(records)} fits", flush=True)


if __name__ == "__main__":
    main()
