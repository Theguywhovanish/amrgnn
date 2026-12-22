"""Pilot a validation-selected branch width against an ungated width-32 M1."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
if __package__:
    from . import run_matched_five as base
else:
    import run_matched_five as base

PILOT = {"Ceftriaxone", "Ciprofloxacin", "Tetracycline"}
OUT = base.EXP / "m2_width_pilot"


class WithoutString(nn.Module):
    def __init__(self, features, annotations, width):
        super().__init__()
        self.genomic = base.Genomic(features, width)
        self.amr = nn.Sequential(nn.Linear(annotations, width, bias=False), nn.ReLU(), nn.Dropout(.3))
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 32),
                                  nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))

    def forward(self, inputs, enabled=None):
        x, graphs, extra = inputs
        return self.head(torch.cat([self.genomic(x, graphs), self.amr(extra)], dim=1)).flatten()


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans, graphs, calls = base.folds(), base.load_graphs(), base.read_calls()
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix/"presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {s:i for i,s in enumerate(meta["isolates"])}
    results_path = OUT / "folds.csv"
    saved = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
    records = saved.to_dict("records")
    completed = set()
    if records:
        for key, group in saved.groupby(["stage", "drug", "fold"]):
            if sorted(group.model) != ["M1", "M2"]:
                raise ValueError(f"Incomplete saved pair: {key}")
            completed.add(key)
    for stage in ("pilot", "extension"):
        for fold, drug, split, ids, truth, rows in plans:
            if (drug in PILOT) != (stage == "pilot"):
                continue
            if (stage, drug, fold) in completed:
                continue
            cols = np.array([lookup[s] for s in ids])
            bits = (packed[rows[:, None], cols//8] >> (cols%8)) & 1
            genes = base.encode(calls, ids, base.fit_vocabulary(calls, split["train"]))
            inputs = (torch.tensor(bits.T.copy(), dtype=torch.float32, device=device),
                      [base.normalized_adjacency(g.loc[ids,ids].to_numpy()).to(device) for g in graphs],
                      torch.from_numpy(genes).to(device))
            y = torch.tensor(truth, dtype=torch.float32, device=device)
            a, b = len(split["train"]), len(ids)-len(split["test"])
            tr, va, te = slice(0,a), slice(a,b), slice(b,None)
            weights = a/(2*torch.bincount(y[tr].long()).float())
            models, losses = {}, {}
            for width in (32, 16, 64):
                torch.manual_seed(422 + fold)
                model = WithoutString(len(rows), genes.shape[1], width).to(device)
                # Request validation probabilities from the shared best-checkpoint trainer.
                _, epoch = base.fit(model, inputs, None, y, (tr, va, va),
                                    history=base.History(OUT, f"width_{width}", fold, drug))
                with torch.no_grad():
                    logits = model(inputs)[va]
                    losses[width] = nn.functional.binary_cross_entropy_with_logits(
                        logits, y[va], weight=weights[y[va].long()]).item()
                models[width] = model
            selected = min(losses, key=losses.get)
            for name,width in (("M1",32), ("M2",selected)):
                with torch.no_grad():
                    probs = models[width](inputs)[te].sigmoid().cpu().numpy()
                records.append(dict(stage=stage, drug=drug, fold=fold, model=name, width=width,
                                    validation_losses=json.dumps(losses), **base.metrics(truth[te], probs)))
            temporary = OUT / "folds.tmp"
            pd.DataFrame(records).to_csv(temporary,index=False)
            temporary.replace(results_path)
        frame = pd.DataFrame(records)
        if stage == "pilot":
            frame = frame[frame.stage == "pilot"]
        summary = frame.groupby(["drug","model"])[["auroc","balanced_accuracy","resistant_f1"]].mean()
        summary.to_csv(OUT/"summary.csv")
        base.save_named_summary(summary.groupby(level="model").mean(), OUT)
        auc = summary.auroc.unstack()
        delta = auc.M2 - auc.M1
        print(summary.round(4), flush=True)
        if stage == "pilot" and not (delta.mean() > 0 and (delta > 0).sum() >= 2):
            print("Pilot expansion criterion unmet.", flush=True)
            break


if __name__ == "__main__":
    main()
