"""Add frozen isolate ESM-2 features and/or a SMILES CNN to the matched Shared M4."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from . import run_m4_pretraining_controls as controls
else:
    import run_m4_pretraining_controls as controls

runner = controls.runner
base = runner.base
OUT = base.EXP / "shared_m4_modalities"
MODELS = {"Shared M4 + ESM2": (True, False), "Shared M4 + SMILES": (False, True),
          "Shared M4 + ESM2 + SMILES": (True, True)}


class ExtendedM4(controls.joint.JointModel):
    def __init__(self, features, annotations, drugs, protein_width, vocab, esm, smiles):
        super().__init__(features, annotations, drugs)
        backbone_rng = torch.get_rng_state()
        self.protein = nn.Sequential(nn.LayerNorm(protein_width), nn.Linear(protein_width, 32),
                                     nn.ReLU(), nn.Linear(32, 32, bias=False)) if esm else None
        self.chemical = nn.Sequential(base.SmilesEncoder(vocab, 32),
                                      nn.Linear(32, 32, bias=False)) if smiles else None
        # Each addition starts at the baseline function.
        for branch in (self.protein, self.chemical):
            if branch is not None:
                nn.init.zeros_(branch[-1].weight)
        torch.set_rng_state(backbone_rng)

    def hidden_features(self, inputs, nodes, drugs, use_id):
        hidden = super().hidden_features(inputs[:3], nodes, drugs, use_id)
        proteins, tokens = inputs[3:]
        if self.protein is not None:
            hidden = hidden + self.protein(proteins)[nodes]
        if self.chemical is not None:
            hidden = hidden + self.chemical(tokens)[drugs]
        return hidden


@lru_cache(maxsize=1)
def modalities():
    folder = base.EXP / "esm2_amr_embeddings"
    ids = json.loads((folder / "isolate_order.json").read_text())
    vectors = torch.load(folder / "embeddings.pt", weights_only=True, map_location="cpu")
    assert len(set(ids)) == len(ids) == len(vectors) and vectors.ndim == 2 and vectors.isfinite().all()
    drugs = sorted(pd.read_csv(controls.OUT / "summary.csv").antibiotic.unique())
    tokens, vocab = base.load_smiles(drugs)
    return dict(zip(ids, range(len(ids)))), vectors, drugs, torch.tensor([tokens[d] for d in drugs]), len(vocab)


def compare(fold, antibiotic, split, seed, drug_index, n_drugs, inputs, tensors,
            parts, shared_inputs, shared_tensors, shared_drugs):
    lookup, vectors, names, tokens, vocab = modalities()
    assert names[drug_index] == antibiotic and len(names) == n_drugs
    device = inputs[0].device
    ids = split["train"] + split["validation"] + split["test"]
    proteins = vectors[[lookup[i] for i in ids]].to(device)
    tokens = tokens.to(device)
    inputs = (*inputs, proteins, tokens)
    shared_inputs = (*shared_inputs, proteins[:len(split["train"])], tokens)
    folder = OUT / f"fold_{fold:02d}" / antibiotic
    folder.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for subset, filename, indices in (("validation", "validation.csv", parts[1]),
                                      ("test", "predictions.csv", parts[2])):
        reference = pd.read_csv(controls.OUT / folder.relative_to(OUT) / filename, dtype={"id": str})
        assert reference.id.tolist() == split[subset]
        np.testing.assert_array_equal(reference.label, tensors[2][indices].cpu().numpy())
        predictions[subset] = reference[["id", "label", "Shared M4"]].copy()
    records = []
    for name, flags in MODELS.items():
        torch.manual_seed(seed)
        model = ExtendedM4(inputs[0].shape[1], inputs[2].shape[1], n_drugs,
                           proteins.shape[1], vocab, *flags).to(device)
        controls.joint.fit(model, shared_inputs, *shared_tensors,
                           (np.arange(len(shared_drugs)), None, None), True, n_drugs,
                           fixed_updates=controls.UPDATES,
                           history=base.History(OUT, name, fold, antibiotic, "pretrain"))
        with torch.no_grad():
            model.head[1].bias.add_(model.drug_projection(model.drug.weight[drug_index]))
        torch.manual_seed(seed)
        test, epoch, validation = controls.joint.fit(model, inputs, *tensors, parts, False,
                                                     n_drugs, return_validation=True,
                                                     history=base.History(OUT, name, fold, antibiotic, "finetune"))
        predictions["test"][name] = test
        predictions["validation"][name] = validation
        scores = base.metrics(predictions["test"].label.to_numpy(), test)
        records.append(dict(fold=fold, antibiotic=antibiotic, model=name, best_epoch=epoch,
                            vme=1-scores["resistant_recall"], me=1-scores["specificity"], **scores))
    predictions["test"].to_csv(folder / "predictions.csv", index=False)
    predictions["validation"].to_csv(folder / "validation.csv", index=False)
    return records


def summarize(results):
    ref = pd.read_csv(controls.OUT / "fold_metrics.csv").query("model == 'Shared M4'")
    table = pd.concat([ref, results])
    metrics = runner.METRICS
    base.save_named_summary(table.groupby("model")[metrics].mean(), OUT)
    grouped = table.groupby(["antibiotic", "model"])[metrics]
    assert grouped.size().eq(10).all()
    grouped.agg(["mean", "std"]).to_csv(OUT / "per_drug_mean_sd.csv")
    table.groupby(["fold", "model"])[metrics].mean().groupby("model").agg(["mean", "std"]).to_csv(
        OUT / "overall_mean_sd.csv")
    paired = table.pivot(index=["antibiotic", "fold"], columns="model", values=metrics)
    baseline = paired.xs("Shared M4", axis=1, level="model")
    pd.concat({m: paired.xs(m, axis=1, level="model") - baseline for m in MODELS}, axis=1).to_csv(
        OUT / "paired_deltas.csv")


if __name__ == "__main__":
    runner.main(out=OUT, models=MODELS, run_comparison=compare, summarize=summarize)
