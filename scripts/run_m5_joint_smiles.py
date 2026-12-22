"""Compare a SMILES encoder with the saved joint antibiotic-ID model."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

if __package__:
    from . import run_m4_joint_id as joint
    from .train_joint_smiles import SmilesEncoder, load_smiles
else:
    import run_m4_joint_id as joint
    from train_joint_smiles import SmilesEncoder, load_smiles

OUT = joint.base.EXP / "m5_joint_smiles"


class DrugEncoder(nn.Module):
    def __init__(self, drugs):
        super().__init__()
        tokens, vocab = load_smiles(drugs)
        self.register_buffer("tokens", torch.tensor([tokens[d] for d in drugs]))
        self.encoder = SmilesEncoder(len(vocab), joint.WIDTH)

    def forward(self, drugs):
        return self.encoder(self.tokens)[drugs]


def make_model(features, annotations, drugs):
    model = joint.JointModel(features, annotations, len(drugs))
    model.drug = DrugEncoder(drugs)
    return model


def main(out=OUT, reference=joint.OUT):
    joint.main(out=out, variants=((True, "M5"),), model_factory=make_model, reference=reference)
    for fold in range(1, 11):
        a = pd.read_csv(reference / f"fold_{fold:02d}_M4_predictions.csv", dtype={"id": str})
        b = pd.read_csv(out / f"fold_{fold:02d}_M5_predictions.csv", dtype={"id": str})
        pd.testing.assert_frame_equal(a[["id", "drug", "label"]], b[["id", "drug", "label"]])
    keys = ["drug", "fold"]
    a = pd.read_csv(reference / "folds.csv").query("model == 'M4'").set_index(keys)
    b = pd.read_csv(out / "folds.csv").set_index(keys)
    assert a.index.is_unique and b.index.is_unique and set(a.index) == set(b.index)
    metrics = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
    comparison = pd.concat({"M4": a[metrics], "M5": b[metrics],
                            "change": b[metrics] - a[metrics]}, axis=1)
    comparison.to_csv(out / "paired_folds.csv")
    comparison.groupby(level="drug").mean().to_csv(out / "paired_summary.csv")
    print(comparison.mean().unstack().round(5).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=joint.OUT)
    args = parser.parse_args()
    main(out=args.out, reference=args.reference)
