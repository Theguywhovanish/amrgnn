"""Compare drug-conditioned gates on the saved antibiotic-specific unitig panels."""
import copy
import json

import numpy as np
import pandas as pd
import torch

if __package__:
    from . import run_m4_joint_id as joint
    from .run_m4_drug_gates import DrugGatedM4, METRICS
    from .run_m4_transfer import partition_graphs
else:
    import run_m4_joint_id as joint
    from run_m4_drug_gates import DrugGatedM4, METRICS
    from run_m4_transfer import partition_graphs

base = joint.base
OUT = base.EXP / "m4_drug_gates_selected_unitigs"
MODELS = {"M4": joint.JointModel, "M4 + drug gates": DrugGatedM4}


def fit_target(fold, antibiotic, split, ids, truth, rows, labels, frames, calls, packed, lookup, device,
               *, run_comparison=None):
    train_ids = split["train"]
    train_end = len(train_ids)
    test_start = train_end + len(split["validation"])
    partition = np.repeat([0, 1, 2], [train_end, test_start - train_end, len(ids) - test_start])
    columns = np.array([lookup[ident] for ident in ids])
    bits = (packed[rows[:, None], columns // 8] >> (columns % 8)) & 1
    vocabulary = base.fit_vocabulary(calls, train_ids)
    features = torch.tensor(bits.T.copy(), dtype=torch.float32, device=device)
    annotations = torch.from_numpy(base.encode(calls, ids, vocabulary)).to(device)
    target_inputs = (features, partition_graphs(frames, ids, partition, device), annotations)
    target_nodes = torch.arange(len(ids), device=device)
    target_labels = torch.tensor(truth, dtype=torch.float32, device=device)
    target_parts = tuple(np.flatnonzero(partition == p) for p in range(3))
    drug_index = labels.columns.get_loc(antibiotic)
    target_drugs = torch.full_like(target_nodes, drug_index)
    test = target_parts[2]
    reference_path = base.OUT / f"fold_{fold:02d}" / antibiotic / "AMRGNN+AMRFinder" / "predictions.csv"
    reference = pd.read_csv(reference_path, dtype={"id": str})
    assert reference.id.tolist() == split["test"]
    np.testing.assert_array_equal(reference.label, truth[test])

    seed = 422 + fold
    if run_comparison is not None:
        shared_values = labels.loc[train_ids].to_numpy()
        nodes, drugs = np.where(np.isfinite(shared_values))
        shared_graphs = [base.normalized_adjacency(frame.loc[train_ids, train_ids].to_numpy()).to(device)
                         for frame in frames]
        shared_inputs = (features[:train_end], shared_graphs, annotations[:train_end])
        tn, td, ty = (torch.as_tensor(v, device=device) for v in
                      (nodes, drugs, shared_values[nodes, drugs].astype(np.float32)))
        return run_comparison(
            fold, antibiotic, split, seed, drug_index, len(labels.columns),
            target_inputs, (target_nodes, target_drugs, target_labels), target_parts,
            shared_inputs, (tn, td, ty), drugs)
    # Select the shared checkpoint using a subset of outer training isolates.
    inner = np.zeros(train_end, dtype=int)
    inner[np.random.default_rng(seed).permutation(train_end)[:train_end // 10]] = 1
    shared_values = labels.loc[train_ids].to_numpy()
    nodes, drugs = np.where(np.isfinite(shared_values))
    y = shared_values[nodes, drugs].astype(np.float32)
    train, valid = (np.flatnonzero(inner[nodes] == p) for p in (0, 1))
    assert np.bincount(2 * drugs[train] + y[train].astype(int),
                       minlength=2 * len(labels.columns)).min() > 0
    shared_inputs = (features[:train_end], partition_graphs(frames, train_ids, inner, device),
                     annotations[:train_end])
    tn, td, ty = (torch.as_tensor(v, device=device) for v in (nodes, drugs, y))
    result = []
    folder = OUT / f"fold_{fold:02d}" / antibiotic
    folder.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame(dict(id=split["test"], label=truth[test]))
    for name, cls in MODELS.items():
        torch.manual_seed(seed)
        model = cls(len(rows), len(vocabulary), len(labels.columns)).to(device)
        _, pretrain_epoch = joint.fit(model, shared_inputs, tn, td, ty, (train, valid, valid),
                                      True, len(labels.columns),
                                      history=base.History(OUT, name, fold, antibiotic, "pretrain"))
        torch.manual_seed(seed)
        probabilities, epoch = joint.fit(model, target_inputs, target_nodes, target_drugs,
                                         target_labels, target_parts, True, len(labels.columns),
                                         history=base.History(OUT, name, fold, antibiotic, "finetune"))
        score = base.metrics(truth[test], probabilities)
        predictions[name] = probabilities
        result.append(dict(antibiotic=antibiotic, fold=fold, model=name, unitigs=len(rows),
                           pretrain_epoch=pretrain_epoch, best_epoch=epoch,
                           vme=1-score["resistant_recall"], me=1-score["specificity"], **score))
    predictions.to_csv(folder / "predictions.csv", index=False)
    return result


def main(out=OUT, models=MODELS, run_comparison=None, summarize=None):
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans = base.folds()
    labels = pd.concat([pd.Series(y, index=ids, name=drug) for f, drug, _, ids, y, _ in plans
                        if f == 1], axis=1).sort_index(axis=1)
    frames, calls = base.load_graphs(), base.read_calls()
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {ident: index for index, ident in enumerate(meta["isolates"])}
    path = out / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(row["fold"], row["antibiotic"]) for row in records}
    assert len(records) == len(models) * len(done)
    print(f"{len(plans)} antibiotic-fold pairs on {device}, {len(done)} already complete", flush=True)
    for plan in plans:
        fold, drug = plan[:2]
        if (fold, drug) in done:
            continue
        records.extend(fit_target(*plan, labels, frames, calls, packed, lookup, device,
                                  run_comparison=run_comparison))
        temporary = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temporary, index=False)
        temporary.replace(path)
        print(f"{len(records) // len(models)}/{len(plans)} {drug} fold {fold}", flush=True)

    results = pd.DataFrame(records)
    assert len(results) == len(plans) * len(models)
    assert not results.duplicated(["antibiotic", "fold", "model"]).any()
    if summarize is not None:
        summarize(results)
        return
    paired = results.pivot(index=["antibiotic", "fold"], columns="model", values=METRICS)
    delta = paired.xs("M4 + drug gates", level="model", axis=1) - paired.xs("M4", level="model", axis=1)
    delta.to_csv(OUT / "paired_deltas.csv")
    summary = results.groupby(["antibiotic", "model"])[METRICS].mean()
    summary.to_csv(OUT / "summary.csv")
    overall = summary.groupby(level="model").mean()
    overall.to_csv(OUT / "overall.csv")
    display = base.save_named_summary(overall, OUT)
    print(display.set_index("model").drop(columns="model_id").to_string(), flush=True)


if __name__ == "__main__":
    main()
