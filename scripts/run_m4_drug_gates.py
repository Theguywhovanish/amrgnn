"""Test multiplicative drug conditioning on the known-antibiotic M4 folds."""
import pandas as pd
import torch
from torch import nn

if __package__:
    from . import run_m4_joint_id as joint
else:
    import run_m4_joint_id as joint

OUT = joint.base.EXP / "m4_drug_gates"
REFERENCE = joint.base.EXP / "m4_joint_id_10fold_rerun"
BASELINE = "M4"
CONDITIONED = "M4 + drug gates"
METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]


class DrugGatedM4(joint.JointModel):
    def __init__(self, features, annotations, drugs):
        super().__init__(features, annotations, drugs)
        rng = torch.get_rng_state()
        self.drug_scale = nn.Linear(joint.WIDTH, 32, bias=False)
        torch.set_rng_state(rng)
        nn.init.zeros_(self.drug_scale.weight)

    def forward(self, inputs, nodes, drugs, use_id):
        features, graphs, annotations = inputs
        joined = torch.cat([self.genomic(features, graphs), self.amr(annotations)], dim=1)
        scales = 2 * self.gate(joined).sigmoid()
        fused = joined * scales.repeat_interleave(self.width, dim=1)
        hidden = self.head[1](self.head[0](fused))[nodes]
        if use_id:
            embedding = self.drug(drugs)
            hidden = hidden * (1 + self.drug_scale(embedding).tanh())
            hidden = hidden + self.drug_projection(embedding)
        for layer in self.head[2:]:
            hidden = layer(hidden)
        return hidden.flatten()


def factory(features, annotations, drugs, name):
    model = DrugGatedM4 if name == CONDITIONED else joint.JointModel
    return model(features, annotations, len(drugs))


def compare():
    for fold in range(1, 11):
        def scores(name):
            filename = f"fold_{fold:02d}_{name.replace(' ', '_')}_predictions.csv"
            return pd.read_csv(OUT / filename, dtype={"id": str})[["id", "drug", "label"]]
        pd.testing.assert_frame_equal(scores(BASELINE), scores(CONDITIONED))
    folds = pd.read_csv(OUT / "folds.csv")
    assert len(folds) == 360 and folds.groupby(["drug", "model"]).fold.nunique().eq(10).all()
    wide = folds.pivot(index=["drug", "fold"], columns="model", values=METRICS)
    a = wide.xs(BASELINE, axis=1, level="model")
    b = wide.xs(CONDITIONED, axis=1, level="model")
    paired = pd.concat({BASELINE: a, CONDITIONED: b, "change": b - a}, axis=1)
    paired.to_csv(OUT / "paired_folds.csv")
    by_drug = paired.groupby(level="drug").mean()
    by_drug.to_csv(OUT / "paired_summary.csv")
    print(by_drug.mean().unstack().to_string(), flush=True)
    wins = int((by_drug["change"].auroc > 1e-10).sum())
    print(f"AUROC improved for {wins}/{len(by_drug)} antibiotics", flush=True)
    print(by_drug["change"].auroc.sort_values().to_string(), flush=True)


if __name__ == "__main__":
    joint.main(out=OUT, variants=((True, BASELINE), (True, CONDITIONED)),
               reference=REFERENCE, named_factory=factory)
    compare()
