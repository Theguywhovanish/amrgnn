"""Compare gated fusion with the saved M2 results at identical fold-specific widths."""
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from . import run_matched_five as base
    from .run_m2_width_pilot import WithoutString, OUT as M2
else:
    import run_matched_five as base
    from run_m2_width_pilot import WithoutString, OUT as M2

OUT = base.EXP / "m3_gated_fusion"


class GatedFusion(WithoutString):
    def __init__(self, features, annotations, width):
        super().__init__(features, annotations, width)
        cpu_rng = torch.get_rng_state()
        self.gate = nn.Linear(2 * width, 2)
        torch.set_rng_state(cpu_rng)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.width = width

    def forward(self, inputs, enabled=None):
        features, graphs, annotations = inputs
        joined = torch.cat([self.genomic(features, graphs), self.amr(annotations)], dim=1)
        # Start at the ungated M2 mapping and learn a multiplier for each branch.
        scales = 2 * self.gate(joined).sigmoid()
        return self.head(joined * scales.repeat_interleave(self.width, dim=1)).flatten()


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans = base.folds()
    reference = pd.read_csv(M2 / "folds.csv").query("model == 'M2'").set_index(
        ["drug", "fold"], verify_integrity=True)
    assert set(reference.index) == {(drug, fold) for fold, drug, *_ in plans}
    graphs, calls = base.load_graphs(), base.read_calls()
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8,
                       shape=tuple(meta["shape"]))
    lookup = {ident: i for i, ident in enumerate(meta["isolates"])}
    OUT.mkdir(exist_ok=True)
    path = OUT / "folds.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(row["drug"], row["fold"]) for row in records}
    print(f"Starting M3 on {device}, {len(done)}/{len(plans)} folds already saved", flush=True)
    for fold, drug, split, ids, truth, rows in plans:
        if (drug, fold) in done:
            continue
        m2 = reference.loc[(drug, fold)]
        width = int(m2.width)
        assert width in (16, 32, 64)
        cols = np.array([lookup[ident] for ident in ids])
        bits = (packed[rows[:, None], cols // 8] >> (cols % 8)) & 1
        genes = base.encode(calls, ids, base.fit_vocabulary(calls, split["train"]))
        inputs = (
            torch.tensor(bits.T.copy(), dtype=torch.float32, device=device),
            [base.normalized_adjacency(graph.loc[ids, ids].to_numpy()).to(device) for graph in graphs],
            torch.from_numpy(genes).to(device),
        )
        y = torch.tensor(truth, dtype=torch.float32, device=device)
        train_end = len(split["train"])
        test_start = len(ids) - len(split["test"])
        parts = (slice(0, train_end), slice(train_end, test_start), slice(test_start, None))
        torch.manual_seed(422 + fold)
        model = GatedFusion(len(rows), genes.shape[1], width).to(device)
        probabilities, epoch = base.fit(model, inputs, None, y, parts,
                                        history=base.History(OUT, "M3", fold, drug))
        scores = base.metrics(truth[parts[2]], probabilities)
        assert scores["test_n"] == m2.test_n and scores["tn"] + scores["fp"] == m2.tn + m2.fp
        records.append(dict(drug=drug, fold=fold, model="M3", width=width, best_epoch=epoch, **scores))
        temp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temp, index=False)
        temp.replace(path)
        print(f"{len(records)}/{len(plans)} {drug} fold {fold} AUROC {scores['auroc']:.4f}", flush=True)
    results = pd.DataFrame(records).set_index(["drug", "fold"], verify_integrity=True)
    assert set(results.index) == set(reference.index)
    columns = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "resistant_recall", "specificity"]
    paired = pd.concat({"M2": reference[columns], "M3": results[columns],
                        "change": results[columns] - reference[columns]}, axis=1)
    paired.to_csv(OUT / "paired_folds.csv")
    base.save_named_summary(results.groupby("model")[columns].mean(), OUT)
    paired.groupby(level="drug").mean().to_csv(OUT / "summary.csv")
    print(paired.mean().unstack().round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
