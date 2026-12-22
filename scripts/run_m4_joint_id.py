"""Evaluate antibiotic identity in a shared laboratory R/S classifier."""
import copy
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn

if __package__:
    from . import run_matched_five as base
    from .run_m3_gated_fusion import GatedFusion
else:
    import run_matched_five as base
    from run_m3_gated_fusion import GatedFusion

OUT = base.EXP / "m4_joint_id"
WIDTH = 64


class JointModel(GatedFusion):
    def __init__(self, features, annotations, drugs):
        super().__init__(features, annotations, WIDTH)
        self.drug = nn.Embedding(drugs, WIDTH)
        self.drug_projection = nn.Linear(WIDTH, 32, bias=False)
        nn.init.zeros_(self.drug_projection.weight)

    def hidden_features(self, inputs, nodes, drugs, use_id):
        features, graphs, annotations = inputs
        joined = torch.cat([self.genomic(features, graphs), self.amr(annotations)], dim=1)
        scales = 2 * self.gate(joined).sigmoid()
        hidden = self.head[1](self.head[0](joined * scales.repeat_interleave(WIDTH, dim=1)))[nodes]
        if use_id:
            hidden = hidden + self.drug_projection(self.drug(drugs))
        return hidden

    def forward(self, inputs, nodes, drugs, use_id):
        hidden = self.hidden_features(inputs, nodes, drugs, use_id)
        for layer in self.head[2:]:
            hidden = layer(hidden)
        return hidden.flatten()


def shared_labels():
    labels = []
    for fold, drug, _, ids, truth, _ in base.folds():
        if fold == 1:
            labels.append(pd.Series(truth, index=ids, name=drug))
    return pd.concat(labels, axis=1).sort_index().sort_index(axis=1)


def make_folds(labels, nodes, drugs, truth):
    for seed in range(422, 522):
        chunks = [test for _, test in KFold(10, shuffle=True, random_state=seed).split(labels)]
        membership = np.empty(len(labels), dtype=int)
        for i, chunk in enumerate(chunks):
            membership[chunk] = i
        counts = np.bincount((membership[nodes] * labels.shape[1] + drugs) * 2 + truth,
                             minlength=20 * labels.shape[1])
        if counts.min() > 0:
            return seed, membership
    raise ValueError("Could not build ten isolate folds with both labels for each antibiotic")


def fit(model, inputs, nodes, drugs, truth, partitions, use_id, n_drugs,
        return_validation=False, fixed_updates=None, history=None):
    train, valid, test = partitions
    counts = torch.bincount(2 * drugs[train] + truth[train].long(), minlength=2*n_drugs)
    observed = counts > 0
    weights = len(train) / (observed.sum() * counts.clamp_min(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)

    def loss(logits, part):
        return nn.functional.binary_cross_entropy_with_logits(
            logits, truth[part], weight=weights[2 * drugs[part] + truth[part].long()])

    best = float("inf")
    for epoch in range(1, (100 if fixed_updates is None else fixed_updates) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = loss(model(inputs, nodes[train], drugs[train], use_id), train)
        train_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        if fixed_updates is not None:
            if history is not None:
                history.record(epoch, train_loss)
            continue
        model.eval()
        with torch.no_grad():
            val_logits = model(inputs, nodes[valid], drugs[valid], use_id)
            score = loss(val_logits, valid).item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        if score < best:
            best, best_epoch, state = score, epoch, copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, y=truth[valid], probability=val_logits.sigmoid(),
                           val_loss=score, best_epoch=best_epoch)
        if epoch - best_epoch >= 15:
            break
    if fixed_updates is not None:
        model.eval()
        return None, fixed_updates
    model.load_state_dict(state)
    with torch.no_grad():
        probabilities = model(inputs, nodes[test], drugs[test], use_id).sigmoid().cpu().numpy()
        if return_validation:
            validation = model(inputs, nodes[valid], drugs[valid], use_id).sigmoid().cpu().numpy()
            return probabilities, best_epoch, validation
    return probabilities, best_epoch


def main(out=OUT, variants=None, model_factory=None, reference=None, cold_drug=False,
         named_factory=None, save_validation=False):
    if variants is None:
        variants = ((False, "Joint M3"), (True, "M4"))
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = shared_labels()
    ids = labels.index.tolist()
    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    seed, membership = make_folds(labels, nodes, drugs, truth)
    splits = pd.DataFrame(dict(id=ids, test_fold=membership + 1))
    if reference is not None:
        pd.testing.assert_frame_equal(splits, pd.read_csv(reference/"splits.csv", dtype={"id":str}))
    splits.to_csv(out/"splits.csv", index=False)
    graphs = [base.normalized_adjacency(g.loc[ids, ids].to_numpy()).to(device)
              for g in base.load_graphs()]
    calls = base.read_calls()
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix/"matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix/"presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {ident: i for i, ident in enumerate(meta["isolates"])}
    cols = np.array([lookup[ident] for ident in ids])
    # Fixed random candidate pool. Select variable unitigs using training isolates only.
    candidates = np.sort(np.random.default_rng(422).choice(len(packed), 16384, replace=False))
    bits = (packed[candidates[:, None], cols // 8] >> (cols % 8)) & 1
    tn, td, ty = [torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32))]
    path = out/"folds.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    print(f"{len(ids)} isolates, {len(nodes)} labeled pairs, split seed {seed}, {device}", flush=True)
    tasks = range(labels.shape[1] if cold_drug else 10)
    scores_per_task = len(variants) * (1 if cold_drug else labels.shape[1])
    for fold in tasks:
        if sum(row["fold"] == fold + 1 for row in records) == scores_per_task:
            continue
        if cold_drug:
            is_train = membership != 0
            partitions = [np.flatnonzero(mask) for mask in (
                is_train[nodes] & (drugs != fold),
                ~is_train[nodes] & (drugs != fold),
                drugs == fold,
            )]
            assert set(drugs[partitions[0]]) == set(drugs) - {fold}
            assert fold not in drugs[partitions[1]]
        else:
            is_train = (membership != fold) & (membership != (fold + 1) % 10)
            partitions = [np.flatnonzero(mask[nodes]) for mask in
                          (is_train, membership == (fold + 1) % 10, membership == fold)]
        freq = bits[:, is_train].mean(axis=1)
        rank = np.argsort(-freq * (1 - freq), kind="stable")
        selected = rank[freq[rank] * (1 - freq[rank]) > 0][:862]
        assert len(selected) == 862
        vocabulary = base.fit_vocabulary(calls, labels.index[is_train].tolist())
        inputs = (torch.tensor(bits[selected].T.copy(), dtype=torch.float32, device=device),
                  graphs, torch.from_numpy(base.encode(calls, ids, vocabulary)).to(device))
        test = partitions[2]
        for use_id, name in variants:
            torch.manual_seed(422 + fold)
            if named_factory is not None:
                model = named_factory(len(selected), len(vocabulary), labels.columns, name)
            elif model_factory is not None:
                model = model_factory(len(selected), len(vocabulary), labels.columns)
            else:
                model = JointModel(len(selected), len(vocabulary), labels.shape[1])
            model = model.to(device)
            fitted = fit(model, inputs, tn, td, ty, partitions, use_id, labels.shape[1],
                         return_validation=save_validation,
                         history=base.History(out, name, fold + 1, stage="cold_drug" if cold_drug else "joint"))
            probabilities, epoch = fitted[:2]
            if save_validation:
                valid = partitions[1]
                pd.DataFrame(dict(id=labels.index[nodes[valid]], drug=labels.columns[drugs[valid]],
                                  label=truth[valid], probability=fitted[2])).to_csv(
                    out/f"fold_{fold+1:02d}_{name.replace(' ', '_')}_validation.csv", index=False)
            for i, drug in enumerate(labels.columns):
                mask = drugs[test] == i
                if not mask.any():
                    continue
                score = base.metrics(truth[test][mask], probabilities[mask])
                records.append(dict(fold=fold+1, drug=drug, model=name, best_epoch=epoch,
                                    vme=1-score["resistant_recall"], me=1-score["specificity"], **score))
            pd.DataFrame(dict(id=labels.index[nodes[test]], drug=labels.columns[drugs[test]],
                              label=truth[test], probability=probabilities)).to_csv(
                                  out/f"fold_{fold+1:02d}_{name.replace(' ', '_')}_predictions.csv", index=False)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
        task = labels.columns[fold] if cold_drug else f"fold {fold+1}/10"
        print(f"Completed {task}", flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == len(tasks) * scores_per_task and not frame.duplicated(["fold","drug","model"]).any()
    cols = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
    means = frame.groupby(["drug","model"])[cols].mean()
    means.to_csv(out/"summary.csv")
    overall = means.groupby(level="model").mean()
    overall.to_csv(out/"overall.csv")
    display = base.save_named_summary(overall, out, stage="cold_drug" if cold_drug else "joint")
    print(display.set_index("model").drop(columns="model_id").to_string(), flush=True)


if __name__ == "__main__":
    main()
