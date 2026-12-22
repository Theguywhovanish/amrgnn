"""Apply M4 pretraining to the original per-antibiotic 10-fold protocol."""
import copy
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from . import run_matched_five as base
else:
    import run_matched_five as base

OUT = base.EXP / "m4_transfer_original_folds"
AMR = base.MODELS["AMRGNN+AMRFinder"]
SMILES = base.MODELS["AMRGNN+AMRFinder+SMILES"]
MODELS = ("AMRFinder", "AMRFinder + SMILES", "Fine-tuned M4")
METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]


def pretrain(model, inputs, labels, target_drug_index, seed, *, history=None):
    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    device = inputs[0].device
    node, drug, target = [torch.as_tensor(x, device=device) for x in (nodes, drugs, truth)]
    counts = torch.bincount(2 * drug + target, minlength=2 * labels.shape[1])
    assert counts.min().item() > 0
    weights = (len(target) / (2 * labels.shape[1] * counts))[2 * drug + target]

    torch.manual_seed(seed)
    embedding = nn.Embedding(labels.shape[1], 64).to(device)
    projection = nn.Linear(64, 48, bias=False).to(device)
    nn.init.zeros_(projection.weight)
    parameters = [*model.parameters(), *embedding.parameters(), *projection.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=.001, weight_decay=.0001)
    model.train()
    for epoch in range(1, 101):
        optimizer.zero_grad(set_to_none=True)
        hidden = model.head[1](model.head[0](model.fused_features(inputs, AMR)))[node]
        hidden = hidden + projection(embedding(drug))
        for layer in model.head[2:]:
            hidden = layer(hidden)
        loss = nn.functional.binary_cross_entropy_with_logits(
            hidden.flatten(), target.float(), weight=weights,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 5, error_if_nonfinite=True)
        optimizer.step()
        if history is not None:
            history.record(epoch, loss)
    with torch.no_grad():
        model.head[1].bias.add_(projection(embedding.weight[target_drug_index]))


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans = base.folds()
    drugs = sorted({drug for _, drug, *_ in plans})
    labels = pd.concat(
        [pd.Series(y, index=ids, name=drug) for fold, drug, _, ids, y, _ in plans if fold == 1],
        axis=1,
    ).loc[:, drugs]
    frames, calls = base.load_graphs(), base.read_calls()
    encoded, vocab = base.load_smiles(drugs)
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {ident: index for index, ident in enumerate(meta["isolates"])}
    embeddings = torch.load(base.EXP / "esm2_amr_embeddings/embeddings.pt",
                            weights_only=True, map_location="cpu")
    # Match the earlier initialization. The ESM branch is disabled throughout.
    esm_width = embeddings.shape[1]
    path = OUT / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(row["fold"], row["antibiotic"]) for row in records}
    assert len(records) == len(done) * len(MODELS)
    print(f"{len(plans)} antibiotic–fold pairs on {device}, {len(done)} already saved", flush=True)

    for fold, antibiotic, split, ids, truth, rows in plans:
        if (fold, antibiotic) in done:
            continue
        train_ids = split["train"]
        assert ids[:len(train_ids)] == train_ids
        cols = np.array([lookup[ident] for ident in ids])
        bits = (packed[rows[:, None], cols // 8] >> (cols % 8)) & 1
        vocabulary = base.fit_vocabulary(calls, train_ids)
        x = torch.as_tensor(bits.T.copy(), dtype=torch.float32, device=device)
        genes = torch.from_numpy(base.encode(calls, ids, vocabulary)).to(device)
        tokens = torch.as_tensor([encoded[antibiotic]], device=device)
        graphs = [base.normalized_adjacency(frame.loc[ids, ids].to_numpy()).to(device)
                  for frame in frames]
        inputs = (x, graphs, genes, None, tokens)
        train_end = len(train_ids)
        test_start = train_end + len(split["validation"])
        parts = (slice(0, train_end), slice(train_end, test_start), slice(test_start, None))
        y = torch.as_tensor(truth, dtype=torch.float32, device=device)
        folder = OUT / f"fold_{fold:02d}" / antibiotic
        folder.mkdir(parents=True, exist_ok=True)
        old = base.OUT / f"fold_{fold:02d}" / antibiotic / "AMRGNN+AMRFinder" / "predictions.csv"
        if old.is_file():
            saved = pd.read_csv(old, dtype={"id": str})
            assert saved.id.tolist() == split["test"]
            np.testing.assert_array_equal(saved.label, truth[parts[2]])

        seed = 422 + fold
        torch.manual_seed(seed)
        initial = base.Classifier(len(rows), len(vocabulary), esm_width, len(vocab)).to(device)
        shared_graphs = [
            base.normalized_adjacency(frame.loc[train_ids, train_ids].to_numpy()).to(device)
            for frame in frames
        ]
        shared = copy.deepcopy(initial)
        pretrain(shared, (x[:train_end], shared_graphs, genes[:train_end], None, tokens),
                 labels.loc[train_ids], drugs.index(antibiotic), seed,
                 history=base.History(OUT, MODELS[-1], fold, antibiotic, "pretrain"))
        for name, enabled in zip(MODELS, (AMR, SMILES, AMR)):
            model = shared if name == MODELS[-1] else copy.deepcopy(initial)
            torch.manual_seed(seed)
            probabilities, epoch = base.fit(model, inputs, enabled, y, parts,
                                            history=base.History(OUT, name, fold, antibiotic))
            score = base.metrics(truth[parts[2]], probabilities)
            pd.DataFrame(dict(id=split["test"], label=truth[parts[2]], probability=probabilities)).to_csv(
                folder / f"{name}_predictions.csv", index=False,
            )
            records.append(dict(fold=fold, antibiotic=antibiotic, model=name, best_epoch=epoch,
                                vme=1-score["resistant_recall"], me=1-score["specificity"], **score))
        temporary = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temporary, index=False)
        temporary.replace(path)
        print(f"{len(records) // len(MODELS)}/{len(plans)} {antibiotic}, fold {fold}", flush=True)
    data = pd.DataFrame(records)
    assert len(data) == 540 and not data.duplicated(["antibiotic", "fold", "model"]).any()
    means = data.groupby(["antibiotic", "model"])[METRICS].mean()
    means.to_csv(OUT / "summary.csv")
    overall = means.groupby(level="model").mean()
    overall.to_csv(OUT / "overall.csv")
    display = base.save_named_summary(overall, OUT)
    scores = data.pivot(index=["antibiotic", "fold"], columns="model", values=METRICS)
    changes = {
        baseline: scores.xs("Fine-tuned M4", level="model", axis=1)
        - scores.xs(baseline, level="model", axis=1)
        for baseline in MODELS[:2]
    }
    pd.concat(changes, axis=1).to_csv(OUT / "paired_deltas.csv")
    print(display.set_index("model").drop(columns="model_id").to_string(), flush=True)


if __name__ == "__main__":
    main()
