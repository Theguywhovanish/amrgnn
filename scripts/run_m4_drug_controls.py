"""Run paired antibiotic representation controls and leave-one-antibiotic-out CV."""
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import normalize

import run_m4_joint_id as joint

OUT = joint.base.EXP / "m4_drug_controls"
REFERENCE = joint.base.EXP / "m4_joint_id_10fold_rerun"
FP_SIZE = 2048
METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]


def fingerprints(drugs):
    sys.path.insert(0, str(OUT / "deps"))
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    table = pd.read_csv(joint.base.ROOT / "drug_smiles/antibiotic_smiles_20_drugs.csv").set_index("antibiotic")
    aliases = {"Cefuroxime": "Cefuroxime sodium", "Piperacillin": "Piperacillin/Tazobactam",
               "Trimethoprim": "Trimethoprim/Sulfamethoxazole"}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
    vectors = []
    for drug in drugs:
        molecule = Chem.MolFromSmiles(table.loc[aliases.get(drug, drug), "smiles"])
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {drug}")
        vectors.append(generator.GetFingerprintAsNumPy(molecule))
    return normalize(torch.tensor(np.stack(vectors), dtype=torch.float32))


class DrugFeatures(nn.Module):
    def __init__(self, features, drug_id):
        super().__init__()
        self.register_buffer("features", features)
        self.drug_id = drug_id
        self.projection = nn.Linear(FP_SIZE, joint.WIDTH, bias=False)

    def forward(self, indices):
        z = self.projection(self.features)[indices]
        return z if self.drug_id is None else z + self.drug_id(indices)


def run(out, drug_features, cold_drug):
    names = list(drug_features)
    if cold_drug:
        variants = ((False, "No drug input"), (True, names[0]))
    else:
        variants = tuple((True, name) for name in ["M4", *names])
    def factory(features, annotations, drugs, name):
        model = joint.JointModel(features, annotations, len(drugs))
        if name in drug_features:
            model.drug = DrugFeatures(drug_features[name], None if cold_drug else model.drug)
        return model

    joint.main(out=out, variants=variants, named_factory=factory, reference=REFERENCE,
               cold_drug=cold_drug)
    reference = variants[0][1]
    frame = pd.read_csv(out / "folds.csv")
    for task, rows in frame.groupby("fold"):
        expected = None
        for _, name in variants:
            path = out / f"fold_{task:02d}_{name.replace(' ', '_')}_predictions.csv"
            observed = pd.read_csv(path, dtype={"id": str})[["id", "drug", "label"]]
            assert len(observed) == rows.loc[rows.model == name, "test_n"].sum()
            if expected is None:
                expected = observed
                if not cold_drug:
                    prior_path = REFERENCE / f"fold_{task:02d}_M4_predictions.csv"
                    prior = pd.read_csv(prior_path, dtype={"id": str})
                    pd.testing.assert_frame_equal(expected, prior[["id", "drug", "label"]])
            else:
                pd.testing.assert_frame_equal(expected, observed)
    scores = frame.pivot(index=["drug", "fold"], columns="model", values=METRICS)
    baseline = scores.xs(reference, level="model", axis=1)
    deltas = {name: scores.xs(name, level="model", axis=1) - baseline
              for _, name in variants[1:]}
    if not cold_drug:
        deltas["Fingerprint vs random"] = deltas[names[1]] - deltas[names[0]]
    paired = pd.concat(deltas, axis=1)
    paired.to_csv(out / "paired_deltas.csv")
    print(paired.mean().unstack().round(5).to_string(), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    drugs = joint.shared_labels().columns
    fingerprint = fingerprints(drugs)
    rng = torch.Generator().manual_seed(982)
    random = normalize(torch.randn(fingerprint.shape, generator=rng))
    run(OUT / "seen_drugs", {"M4 + random": random, "M4 + fingerprint": fingerprint}, False)
    run(OUT / "held_out_drug", {"Fingerprint": fingerprint}, True)


if __name__ == "__main__":
    main()
