"""Train and evaluate the two-stage SMILES-GINE + ID-dropout FiLM AMR model.

Stage 1: Train IsolateBranch + AntibioticBranch (GINE + ID dropout) + FiLMFusion
         + SharedTrunk + ClassificationHead jointly across all antibiotics.
Stage 2: Freeze the AntibioticBranch (and optionally FiLM) and fine-tune per
         antibiotic on each antibiotic's outer train/val/test split.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from experiment_outputs import run_output, run_status, task_indices  # noqa: E402
import run_matched_five as base  # noqa: E402
import run_m4_joint_id as joint  # noqa: E402
from run_m4_transfer import partition_graphs  # noqa: E402
from src.amr_drug_film import (  # noqa: E402
    AMRDrugFiLMModel,
    build_drug_fingerprints,
    build_drug_graphs,
    load_antibiotic_smiles,
)
from plot_drug_embeddings import save_drug_embedding_diagnostic  # noqa: E402

METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
DEFAULT_OUT = base.EXP / "amr_drug_film"
M4_REFERENCE = base.EXP / "m4_pretraining_controls/fold_metrics.csv"


def fit_film(
    model: AMRDrugFiLMModel,
    inputs: tuple,
    nodes: torch.Tensor,
    drugs: torch.Tensor,
    truth: torch.Tensor,
    partitions: tuple,
    n_drugs: int,
    *,
    use_id: bool = True,
    max_epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    fixed_updates: int | None = None,
    return_validation: bool = False,
    history=None,
):
    """Fit AMRDrugFiLMModel with per-(drug, class) balanced BCE loss."""
    train, valid, test = partitions
    counts = torch.bincount(2 * drugs[train] + truth[train].long(), minlength=2 * n_drugs)
    observed = counts > 0
    weights = len(train) / (observed.sum() * counts.clamp_min(1))
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters available for optimization.")
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    def compute_loss(logits, part):
        return nn.functional.binary_cross_entropy_with_logits(
            logits,
            truth[part],
            weight=weights[2 * drugs[part] + truth[part].long()],
        )

    best = float("inf")
    best_epoch = 0
    state = None
    total_epochs = max_epochs if fixed_updates is None else fixed_updates
    for epoch in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss = compute_loss(model(inputs, nodes[train], drugs[train], use_id=use_id), train)
        train_loss.backward()
        nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
        optimizer.step()
        if fixed_updates is not None:
            if history is not None:
                history.record(epoch, train_loss)
            continue
        model.eval()
        with torch.no_grad():
            val_logits = model(inputs, nodes[valid], drugs[valid], use_id=use_id)
            score = compute_loss(val_logits, valid).item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        if score < best:
            best = score
            best_epoch = epoch
            state = copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, y=truth[valid], probability=val_logits.sigmoid(),
                           val_loss=score, best_epoch=best_epoch)
        if epoch - best_epoch >= patience:
            break

    if fixed_updates is not None:
        model.eval()
        return None, fixed_updates

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        probabilities = model.predict_proba(inputs, nodes[test], drugs[test], use_id=use_id).cpu().numpy()
        if return_validation:
            validation = model.predict_proba(inputs, nodes[valid], drugs[valid], use_id=use_id).cpu().numpy()
            return probabilities, best_epoch, validation
    return probabilities, best_epoch


def load_unitig_memmap():
    matrix = base.EXP / "paper_unitig_rebuild/merged"
    meta = json.loads((matrix / "matrix.json").read_text())
    assert meta["bit_order"] == "little"
    packed = np.memmap(matrix / "presence.bits", mode="r", dtype=np.uint8, shape=tuple(meta["shape"]))
    lookup = {ident: index for index, ident in enumerate(meta["isolates"])}
    return packed, lookup


def run_two_stage(args) -> None:
    """Run Stage 1 (all drugs) -> Stage 2 (drug branch frozen, per-antibiotic) evaluation."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    plans = base.folds()
    labels = pd.concat(
        [pd.Series(y, index=ids, name=drug) for f, drug, _, ids, y, _ in plans if f == 1],
        axis=1,
    ).sort_index(axis=1)
    all_drugs = labels.columns.tolist()
    smiles_by_drug = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles_by_drug) if args.drug_encoder == "gine" else None
    drug_fingerprints = build_drug_fingerprints(all_drugs, smiles_by_drug) if args.drug_encoder == "fingerprint" else None

    selected_folds = set(args.folds) if args.folds else None
    selected_drugs = set(args.drugs) if args.drugs else None
    if args.smoke:
        if selected_folds is None:
            selected_folds = {1}
        if selected_drugs is None:
            selected_drugs = {"Ceftriaxone", "Ciprofloxacin", "Gentamicin"}

    active_plans = [
        plan
        for plan in plans
        if (selected_folds is None or plan[0] in selected_folds)
        and (selected_drugs is None or plan[1] in selected_drugs)
    ]
    if not active_plans:
        raise ValueError("No matching (fold, antibiotic) tasks selected.")

    frames, calls = base.load_graphs(), base.read_calls()
    packed, lookup = load_unitig_memmap()
    model_name = "AMRDrugFiLM"
    path = out / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if (path.exists() and not args.overwrite) else []
    done = {(int(r["fold"]), r["antibiotic"]) for r in records}
    print(
        f"Running {len(active_plans)} tasks ({len(done)} already done) on {device} "
        f"[stage1={args.stage1_epochs}, stage2={args.stage2_epochs}, "
        f"id_dropout={args.id_dropout}, freeze_film={args.freeze_film}]",
        flush=True,
    )
    started = time.monotonic()

    for idx_plan, (fold, antibiotic, split, ids, truth, rows) in enumerate(active_plans, 1):
        if (fold, antibiotic) in done:
            continue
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
        test_idx = target_parts[2]

        shared_values = labels.loc[train_ids].to_numpy()
        s_nodes, s_drugs = np.where(np.isfinite(shared_values))
        shared_graphs = [
            base.normalized_adjacency(frame.loc[train_ids, train_ids].to_numpy()).to(device)
            for frame in frames
        ]
        shared_inputs = (features[:train_end], shared_graphs, annotations[:train_end])
        sn, sd, sy = (
            torch.as_tensor(v, device=device)
            for v in (s_nodes, s_drugs, shared_values[s_nodes, s_drugs].astype(np.float32))
        )

        seed = 422 + fold
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = AMRDrugFiLMModel(
            n_unitigs=len(rows),
            n_amr=len(vocabulary),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            drug_encoder=args.drug_encoder,
            drug_fingerprints=drug_fingerprints,
            width=args.width,
            trunk_dim=args.trunk_dim,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            id_dropout=args.id_dropout,
        ).to(device)

        # Stage 1: train shared trunk + drug branch + FiLM across all drugs.
        _, stage1_updates = fit_film(
            model,
            shared_inputs,
            sn,
            sd,
            sy,
            (np.arange(len(s_drugs)), None, None),
            len(all_drugs),
            use_id=True,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fixed_updates=args.stage1_epochs,
            history=base.History(out, model_name, fold, antibiotic, "pretrain", encoder=args.drug_encoder),
        )

        if idx_plan == 1 or args.plot_all_stage1:
            diag = save_drug_embedding_diagnostic(
                model.extract_drug_embeddings(use_id=False).numpy(),
                model.extract_drug_embeddings(use_id=True).numpy(),
                all_drugs,
                out / "diagnostics",
                prefix=f"stage1_fold_{fold:02d}_{antibiotic}",
                seed=seed,
            )
            print(
                f"Stage 1 drug diagnostic ({diag['structure_only']['cosine_gap']:.3f} cos gap): {diag['verdict']}",
                flush=True,
            )

        # Stage 2: freeze drug branch and fine-tune per antibiotic.
        model.freeze_drug_branch(freeze_film=args.freeze_film)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        test_prob, best_epoch, val_prob = fit_film(
            model,
            target_inputs,
            target_nodes,
            target_drugs,
            target_labels,
            target_parts,
            len(all_drugs),
            use_id=True,
            max_epochs=args.stage2_epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            return_validation=True,
            history=base.History(out, model_name, fold, antibiotic, "finetune", encoder=args.drug_encoder),
        )

        score = base.metrics(truth[test_idx], test_prob)
        folder = out / f"fold_{fold:02d}" / antibiotic
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"id": split["test"], "label": truth[test_idx], model_name: test_prob}
        ).to_csv(folder / "predictions.csv", index=False)
        pd.DataFrame(
            {"id": split["validation"], "label": truth[target_parts[1]], model_name: val_prob}
        ).to_csv(folder / "validation.csv", index=False)

        records.append(
            dict(
                fold=fold,
                antibiotic=antibiotic,
                model=model_name,
                unitigs=len(rows),
                stage1_updates=stage1_updates,
                best_epoch=best_epoch,
                vme=1.0 - score["resistant_recall"],
                me=1.0 - score["specificity"],
                **score,
            )
        )
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
        print(
            f"[{idx_plan}/{len(active_plans)}] fold={fold} {antibiotic}: "
            f"AUROC={score['auroc']:.4f} BAcc={score['balanced_accuracy']:.4f} "
            f"(epoch={best_epoch})",
            flush=True,
        )

    results = pd.DataFrame(records)
    summary = results.groupby(["antibiotic", "model"])[METRICS].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    overall = results.groupby("model")[METRICS].mean()
    overall.to_csv(out / "overall.csv")
    display = base.save_named_summary(overall, out, encoder=args.drug_encoder)

    if M4_REFERENCE.is_file() and not args.smoke:
        ref = pd.read_csv(M4_REFERENCE).query("model == 'Shared M4'")
        merged = results.merge(
            ref[["fold", "antibiotic", *METRICS]],
            on=["fold", "antibiotic"],
            suffixes=("", "_shared_m4"),
        )
        if not merged.empty:
            for metric in METRICS:
                merged[f"{metric}_delta"] = merged[metric] - merged[f"{metric}_shared_m4"]
            merged.to_csv(out / "paired_vs_shared_m4.csv", index=False)

    manifest = {
        "status": run_status(args.smoke, len(results), len(plans)),
        "mode": "two_stage",
        "device": str(device),
        "tasks": len(results),
        "elapsed_seconds": time.monotonic() - started,
        "hyperparameters": {
            "width": args.width,
            "trunk_dim": args.trunk_dim,
            "gine_hidden_dim": args.gine_hidden_dim,
            "gine_layers": args.gine_layers,
            "gine_dropout": args.gine_dropout,
            "drug_encoder": args.drug_encoder,
            "id_dropout": args.id_dropout,
            "freeze_film": args.freeze_film,
            "stage1_epochs": args.stage1_epochs,
            "stage2_epochs": args.stage2_epochs,
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "overall": overall.to_dict(orient="index"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(display.set_index("model").drop(columns="model_id").round(5).to_string(), flush=True)


def run_joint_or_cold(args) -> None:
    """Run Stage 1 joint 10-fold CV or leave-one-antibiotic-out cold-drug evaluation."""
    cold_drug = args.mode == "cold_drug"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    smiles_by_drug = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles_by_drug) if args.drug_encoder == "gine" else None
    drug_fingerprints = build_drug_fingerprints(all_drugs, smiles_by_drug) if args.drug_encoder == "fingerprint" else None
    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    seed, membership = joint.make_folds(labels, nodes, drugs, truth)
    pd.DataFrame({"id": ids, "test_fold": membership + 1}).to_csv(out / "splits.csv", index=False)

    graphs = [
        base.normalized_adjacency(g.loc[ids, ids].to_numpy()).to(device)
        for g in base.load_graphs()
    ]
    calls = base.read_calls()
    packed, lookup = load_unitig_memmap()
    cols = np.array([lookup[ident] for ident in ids])
    candidates = np.sort(np.random.default_rng(422).choice(len(packed), 16384, replace=False))
    bits = (packed[candidates[:, None], cols // 8] >> (cols % 8)) & 1
    tn, td, ty = (
        torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32))
    )

    total_tasks = len(all_drugs) if cold_drug else 10
    tasks = task_indices(total_tasks, args.folds, args.smoke)

    records = []
    use_id = not cold_drug
    model_name = "AMRDrugFiLM (cold-drug)" if cold_drug else "AMRDrugFiLM (joint)"
    started = time.monotonic()

    for task in tasks:
        if cold_drug:
            is_train = membership != 0
            partitions = tuple(
                np.flatnonzero(mask)
                for mask in (
                    is_train[nodes] & (drugs != task),
                    ~is_train[nodes] & (drugs != task),
                    drugs == task,
                )
            )
        else:
            is_train = (membership != task) & (membership != (task + 1) % 10)
            partitions = tuple(
                np.flatnonzero(mask[nodes])
                for mask in (is_train, membership == (task + 1) % 10, membership == task)
            )
        freq = bits[:, is_train].mean(axis=1)
        rank = np.argsort(-freq * (1 - freq), kind="stable")
        selected = rank[freq[rank] * (1 - freq[rank]) > 0][:862]
        vocabulary = base.fit_vocabulary(calls, labels.index[is_train].tolist())
        inputs = (
            torch.tensor(bits[selected].T.copy(), dtype=torch.float32, device=device),
            graphs,
            torch.from_numpy(base.encode(calls, ids, vocabulary)).to(device),
        )

        torch.manual_seed(422 + task)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(422 + task)
        model = AMRDrugFiLMModel(
            n_unitigs=len(selected),
            n_amr=len(vocabulary),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            drug_encoder=args.drug_encoder,
            drug_fingerprints=drug_fingerprints,
            width=args.width,
            trunk_dim=args.trunk_dim,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            id_dropout=args.id_dropout,
        ).to(device)

        probabilities, epoch = fit_film(
            model,
            inputs,
            tn,
            td,
            ty,
            partitions,
            len(all_drugs),
            use_id=use_id,
            history=base.History(out, model_name, task + 1, stage=args.mode, encoder=args.drug_encoder),
            max_epochs=args.stage2_epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        test_idx = partitions[2]
        for drug_idx, drug_name in enumerate(all_drugs):
            mask = drugs[test_idx] == drug_idx
            if not mask.any():
                continue
            score = base.metrics(truth[test_idx][mask], probabilities[mask])
            records.append(
                dict(
                    fold=task + 1,
                    antibiotic=drug_name,
                    model=model_name,
                    best_epoch=epoch,
                    vme=1.0 - score["resistant_recall"],
                    me=1.0 - score["specificity"],
                    **score,
                )
            )
        pd.DataFrame(
            {
                "id": labels.index[nodes[test_idx]],
                "drug": labels.columns[drugs[test_idx]],
                "label": truth[test_idx],
                "probability": probabilities,
            }
        ).to_csv(out / f"task_{task + 1:02d}_predictions.csv", index=False)
        label_task = all_drugs[task] if cold_drug else f"fold {task + 1}/10"
        print(f"Completed {label_task}", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(out / "folds.csv", index=False)
    summary = frame.groupby(["antibiotic", "model"])[METRICS].mean()
    summary.to_csv(out / "summary.csv")
    overall = summary.groupby(level="model").mean()
    overall.to_csv(out / "overall.csv")
    display = base.save_named_summary(overall, out, encoder=args.drug_encoder)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "status": run_status(args.smoke, len(tasks), total_tasks),
                "mode": args.mode,
                "task_numbers": [t + 1 for t in tasks],
                "expected_tasks": total_tasks,
                "split_seed": seed,
                "elapsed_seconds": time.monotonic() - started,
                "overall": overall.to_dict(orient="index"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(display.set_index("model").drop(columns="model_id").round(5).to_string(), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("two_stage", "joint", "cold_drug"), default="two_stage")
    parser.add_argument("--output", type=Path, help="Explicit mode-specific results directory")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--trunk-dim", type=int, default=32)
    parser.add_argument("--gine-hidden-dim", type=int, default=128)
    parser.add_argument("--gine-layers", type=int, default=3)
    parser.add_argument("--gine-dropout", type=float, default=0.1)
    parser.add_argument("--drug-encoder", choices=("gine", "fingerprint"), default="gine")
    parser.add_argument("--id-dropout", type=float, default=0.5)
    parser.add_argument("--plot-all-stage1", action="store_true")
    parser.add_argument("--freeze-film", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--stage2-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--drugs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.smoke:
        if args.stage1_epochs == 100:
            args.stage1_epochs = 3
        if args.stage2_epochs == 100:
            args.stage2_epochs = 3
    args.output = run_output(args, DEFAULT_OUT)
    if args.mode == "two_stage":
        run_two_stage(args)
    else:
        run_joint_or_cold(args)


if __name__ == "__main__":
    main()
