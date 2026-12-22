"""Test whether shared M4 pretraining helps antibiotic-specific classifiers."""
import copy
import json

import numpy as np
import pandas as pd
import torch

if __package__:
    from . import run_m4_joint_id as joint
    from .run_m5_joint_smiles import DrugEncoder
else:
    import run_m4_joint_id as joint
    from run_m5_joint_smiles import DrugEncoder

base = joint.base
OUT = base.EXP / "m4_transfer_10fold"
MODELS = ("AMRFinder", "AMRFinder + SMILES", "Fine-tuned M4")


def partition_graphs(frames, ids, partition, device):
    # Disconnect partitions before normalization so test neighbors never enter
    # training message passing or change training node degrees.
    cross_partition = partition[:, None] != partition[None, :]
    graphs = []
    for frame in frames:
        raw = frame.loc[ids, ids].to_numpy(copy=True)
        raw[cross_partition] = 0
        graphs.append(base.normalized_adjacency(raw).to(device))
    return graphs


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = joint.shared_labels()
    ids = labels.index.tolist()
    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    _, membership = joint.make_folds(labels, nodes, drugs, truth)
    reference = base.EXP / "m4_joint_id_10fold_rerun"
    splits = pd.DataFrame(dict(id=ids, test_fold=membership + 1))
    pd.testing.assert_frame_equal(splits, pd.read_csv(reference / "splits.csv", dtype={"id": str}))
    splits.to_csv(OUT / "splits.csv", index=False)

    frames, calls = base.load_graphs(), base.read_calls()
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {ident: i for i, ident in enumerate(meta["isolates"])}
    cols = np.array([lookup[ident] for ident in ids])
    candidates = np.sort(np.random.default_rng(422).choice(len(packed), 16384, replace=False))
    bits = (packed[candidates[:, None], cols // 8] >> (cols % 8)) & 1
    tn, td, ty = [torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32))]
    single_drug = torch.zeros_like(td)
    path = OUT / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(row["fold"], row["antibiotic"], row["model"]) for row in records}
    assert len(done) == len(records)
    print(f"{len(ids)} isolates, {len(nodes)} labeled pairs, {device}", flush=True)

    for fold in range(1, 11):
        if sum(key[0] == fold for key in done) == len(MODELS) * len(labels.columns):
            continue
        # Saved M4 policy uses the next outer fold for validation.
        partition = np.zeros(len(ids), dtype=int)
        partition[membership == fold % 10] = 1
        partition[membership == fold - 1] = 2
        train_mask = partition == 0
        freq = bits[:, train_mask].mean(axis=1)
        variance = freq * (1 - freq)
        ranked = np.argsort(-variance, kind="stable")
        selected = ranked[variance[ranked] > 0][:862]
        assert len(selected) == 862
        vocabulary = base.fit_vocabulary(calls, labels.index[train_mask].tolist())
        inputs = (torch.tensor(bits[selected].T.copy(), dtype=torch.float32, device=device),
                  partition_graphs(frames, ids, partition, device),
                  torch.from_numpy(base.encode(calls, ids, vocabulary)).to(device))
        parts = tuple(np.flatnonzero(partition[nodes] == p) for p in range(3))
        torch.manual_seed(421 + fold)
        shared = joint.JointModel(len(selected), len(vocabulary), len(labels.columns)).to(device)
        # Select the shared checkpoint on validation across all drugs.
        joint.fit(shared, inputs, tn, td, ty, (parts[0], parts[1], parts[1]), True, len(labels.columns),
                  history=base.History(OUT, "Shared_M4", fold, stage="pretrain"))
        print(f"Fold {fold}/10 shared M4 pretraining complete", flush=True)
        fold_out = OUT / f"fold_{fold:02d}"
        fold_out.mkdir(exist_ok=True)
        torch.save(shared.state_dict(), fold_out / "shared_M4.pt")

        for drug_index, antibiotic in enumerate(labels.columns):
            drug_parts = tuple(part[drugs[part] == drug_index] for part in parts)
            test = drug_parts[2]
            for name in MODELS:
                if (fold, antibiotic, name) in done:
                    continue
                torch.manual_seed(421 + fold)
                if name == "Fine-tuned M4":
                    model = copy.deepcopy(shared)
                    # A single-drug ID contributes a constant to the first head layer.
                    # Fold it into the bias so M4 and the scratch baseline use the same head.
                    with torch.no_grad():
                        model.head[1].bias.add_(model.drug_projection(model.drug.weight[drug_index]))
                else:
                    model = joint.JointModel(len(selected), len(vocabulary), 1).to(device)
                    if name == "AMRFinder + SMILES":
                        model.drug = DrugEncoder([antibiotic]).to(device)
                use_smiles = name == "AMRFinder + SMILES"
                probabilities, epoch = joint.fit(
                    model, inputs, tn, single_drug, ty, drug_parts, use_smiles, 1,
                    history=base.History(OUT, name, fold, antibiotic))
                score = base.metrics(truth[test], probabilities)
                drug_out = fold_out / antibiotic / name
                drug_out.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(dict(id=labels.index[nodes[test]], label=truth[test],
                                  probability=probabilities)).to_csv(drug_out / "predictions.csv", index=False)
                records.append(dict(fold=fold, antibiotic=antibiotic, model=name,
                                    best_epoch=epoch, vme=1-score["resistant_recall"],
                                    me=1-score["specificity"], **score))
                temp = path.with_suffix(".tmp")
                pd.DataFrame(records).to_csv(temp, index=False)
                temp.replace(path)
        print(f"Fold {fold}/10 comparisons complete", flush=True)

    frame = pd.DataFrame(records)
    assert len(frame) == 540 and not frame.duplicated(["fold", "antibiotic", "model"]).any()
    metrics = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
    means = frame.groupby(["antibiotic", "model"])[metrics].mean()
    means.to_csv(OUT / "summary.csv")
    frame.groupby(["antibiotic", "model"])[metrics].std().to_csv(OUT / "std.csv")
    overall = means.groupby(level="model").mean()
    overall.to_csv(OUT / "overall.csv")
    display = base.save_named_summary(overall, OUT)
    print(display.set_index("model").drop(columns="model_id").round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
