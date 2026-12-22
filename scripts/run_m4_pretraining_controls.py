"""Run matched pretraining controls and validation-only VME threshold comparisons."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

if __package__:
    from . import run_drug_gates_selected_unitigs as runner
else:
    import run_drug_gates_selected_unitigs as runner

joint = runner.joint
OUT = runner.base.EXP / "m4_pretraining_controls"
MODELS = ("Scratch", "Target-only pretraining", "Shared M4", "Shared gated M4")
UPDATES = 100
VME_TARGET = .10


def compare(fold, antibiotic, split, seed, drug_index, n_drugs, inputs, tensors,
            parts, shared_inputs, shared_tensors, shared_drugs):
    features, _, annotations = inputs
    nodes, drugs, truth = tensors
    all_pairs = np.arange(len(shared_drugs))
    target_pairs = all_pairs[shared_drugs == drug_index]
    train, valid, test = parts
    assert len(target_pairs) == len(train)
    folder = OUT / f"fold_{fold:02d}" / antibiotic
    folder.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame(dict(id=split["validation"], label=truth[valid].cpu().numpy()))
    predictions = pd.DataFrame(dict(id=split["test"], label=truth[test].cpu().numpy()))
    records = []
    for name in MODELS:
        torch.manual_seed(seed)
        cls = runner.DrugGatedM4 if name == MODELS[3] else joint.JointModel
        model = cls(features.shape[1], annotations.shape[1], n_drugs).to(features.device)
        updates = 0 if name == MODELS[0] else UPDATES
        if updates:
            pairs = target_pairs if name == MODELS[1] else all_pairs
            joint.fit(model, shared_inputs, *shared_tensors, (pairs, None, None),
                      True, n_drugs, fixed_updates=updates,
                      history=runner.base.History(OUT, name, fold, antibiotic, "pretrain"))

        # Use the same head for every fine-tune. Transfer the ID offset into its
        # bias and drop the extra drug scale before downstream training.
        torch.manual_seed(seed)
        target = joint.JointModel(features.shape[1], annotations.shape[1], n_drugs).to(features.device)
        missing, unexpected = target.load_state_dict(model.state_dict(), strict=False)
        assert not missing and unexpected == (["drug_scale.weight"] if name == MODELS[3] else [])
        with torch.no_grad():
            target.head[1].bias.add_(target.drug_projection(target.drug.weight[drug_index]))
        torch.manual_seed(seed)
        test_p, epoch, valid_p = joint.fit(
            target, inputs, nodes, drugs, truth, parts, False, n_drugs, return_validation=True,
            history=runner.base.History(OUT, name, fold, antibiotic, "fit"),
        )
        predictions[name] = test_p
        validation[name] = valid_p
        score = runner.base.metrics(predictions.label.to_numpy(), test_p)
        records.append(dict(fold=fold, antibiotic=antibiotic, model=name,
                            pretraining_updates=updates, best_epoch=epoch,
                            vme=1-score["resistant_recall"], me=1-score["specificity"], **score))
    predictions.to_csv(folder / "predictions.csv", index=False)
    validation.to_csv(folder / "validation.csv", index=False)
    return records


def summarize(frame):
    metrics = runner.METRICS
    means = frame.groupby(["antibiotic", "model"])[metrics].mean()
    means.to_csv(OUT / "summary.csv")
    overall = means.groupby(level="model").mean()
    overall.to_csv(OUT / "overall.csv")
    display = runner.base.save_named_summary(overall, OUT)
    wide = frame.pivot(index=["antibiotic", "fold"], columns="model", values=metrics)
    arms = [wide.xs(name, axis=1, level="model") for name in MODELS]
    pd.concat({"Target-only minus scratch": arms[1] - arms[0],
               "Shared minus target-only": arms[2] - arms[1],
               "Gated minus ungated shared": arms[3] - arms[2]}, axis=1).to_csv(OUT / "paired_deltas.csv")
    print(display.set_index("model").drop(columns="model_id").to_string(), flush=True)
    print(f"Evaluating validation-selected thresholds at VME <= {VME_TARGET:.0%}", flush=True)
    thresholds = []
    for (drug, fold), group in frame.groupby(["antibiotic", "fold"]):
        folder = OUT / f"fold_{fold:02d}" / drug
        valid = pd.read_csv(folder / "validation.csv", dtype={"id": str})
        test = pd.read_csv(folder / "predictions.csv", dtype={"id": str})
        assert set(valid.id).isdisjoint(test.id)
        for row in group.itertuples():
            name = row.model
            fpr, tpr, cutoffs = roc_curve(valid.label, valid[name], drop_intermediate=False)
            feasible = np.flatnonzero(tpr >= 1 - VME_TARGET)
            best = feasible[np.lexsort((-cutoffs[feasible], fpr[feasible]))[0]]
            cutoff = np.nextafter(cutoffs[best], -np.inf)
            score = runner.base.metrics(test.label.to_numpy(), test[name].to_numpy(), threshold=cutoff)
            assert np.isclose(score["auroc"], row.auroc)
            thresholds.append(dict(antibiotic=drug, fold=fold, model=name, threshold=cutoff,
                                   validation_vme=1-tpr[best], validation_me=fpr[best],
                                   vme=1-score["resistant_recall"], me=1-score["specificity"], **score))
    adjusted = pd.DataFrame(thresholds)
    adjusted.to_csv(OUT / "threshold_folds.csv", index=False)
    adjusted.groupby(["antibiotic", "model"])[metrics].mean().to_csv(OUT / "threshold_summary.csv")
    result = adjusted.groupby("model")[metrics].mean()
    result.to_csv(OUT / "threshold_overall.csv")
    print(result.to_string(), flush=True)


if __name__ == "__main__":
    runner.main(out=OUT, models=MODELS, run_comparison=compare, summarize=summarize)
