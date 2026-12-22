"""Train and evaluate the bidirectional isolate <-> atom cross-attention AMR model."""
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
from run_amr_drug_film import load_unitig_memmap  # noqa: E402
from run_m4_transfer import partition_graphs  # noqa: E402
from src.amr_drug_cross_attn import (  # noqa: E402
    AMRDrugCrossAttentionModel,
    build_drug_graphs,
    load_antibiotic_smiles,
)

METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
DEFAULT_OUT = base.EXP / "amr_drug_cross_attn"


def _predict_in_chunks(
    model: AMRDrugCrossAttentionModel,
    inputs: tuple,
    nodes: torch.Tensor,
    drugs: torch.Tensor,
    chunk_size: int | None,
) -> torch.Tensor:
    if not chunk_size or len(nodes) <= chunk_size:
        return model(inputs, nodes, drugs)
    outs = []
    for start in range(0, len(nodes), chunk_size):
        end = start + chunk_size
        outs.append(model(inputs, nodes[start:end], drugs[start:end]))
    return torch.cat(outs, dim=0)


def fit_cross_attn(
    model: AMRDrugCrossAttentionModel,
    inputs: tuple,
    nodes: torch.Tensor,
    drugs: torch.Tensor,
    truth: torch.Tensor,
    partitions: tuple,
    n_drugs: int,
    *,
    max_epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int | None = 4096,
    fixed_updates: int | None = None,
    return_validation: bool = False,
    history=None,
):
    """Fit AMRDrugCrossAttentionModel with per-(drug, class) balanced BCE loss."""
    train, valid, test = partitions
    counts = torch.bincount(2 * drugs[train] + truth[train].long(), minlength=2 * n_drugs)
    observed = counts > 0
    weights = len(train) / (observed.sum() * counts.clamp_min(1))
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters available for optimization.")
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    def pair_loss(idx):
        logits = model(inputs, nodes[idx], drugs[idx])
        return nn.functional.binary_cross_entropy_with_logits(
            logits,
            truth[idx],
            weight=weights[2 * drugs[idx] + truth[idx].long()],
        )

    best = float("inf")
    best_epoch = 0
    state = None
    total_epochs = max_epochs if fixed_updates is None else fixed_updates
    for epoch in range(1, total_epochs + 1):
        model.train()
        if not batch_size or len(train) <= batch_size:
            optimizer.zero_grad(set_to_none=True)
            train_loss = pair_loss(train)
            train_loss.backward()
            updates = 1
            nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
            optimizer.step()
        else:
            train_loss, updates = 0.0, 0
            perm = torch.randperm(len(train), device=truth.device)
            train_t = torch.as_tensor(train, device=truth.device)
            for start in range(0, len(train), batch_size):
                batch_idx = train_t[perm[start : start + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                batch_loss = pair_loss(batch_idx)
                batch_loss.backward()
                if history is not None:
                    train_loss += batch_loss.detach() * (len(batch_idx) / len(train))
                    updates += 1
                nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
                optimizer.step()

        if fixed_updates is not None:
            if history is not None:
                history.record(epoch, train_loss, updates=updates)
            continue

        model.eval()
        with torch.no_grad():
            logits = _predict_in_chunks(model, inputs, nodes[valid], drugs[valid], batch_size)
            score = nn.functional.binary_cross_entropy_with_logits(
                logits,
                truth[valid],
                weight=weights[2 * drugs[valid] + truth[valid].long()],
            ).item()
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        if score < best:
            best = score
            best_epoch = epoch
            state = copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, updates=updates, y=truth[valid],
                           probability=logits.sigmoid(), val_loss=score, best_epoch=best_epoch)
        if epoch == 1 or epoch % 10 == 0:
            print(f"  epoch {epoch}/{total_epochs} val_loss={score:.4f} best={best:.4f} (best_epoch={best_epoch})", flush=True)
        if epoch - best_epoch >= patience:
            break

    if fixed_updates is not None:
        model.eval()
        return None, fixed_updates

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        probabilities = _predict_in_chunks(
            model, inputs, nodes[test], drugs[test], batch_size
        ).sigmoid().cpu().numpy()
        if return_validation:
            validation = _predict_in_chunks(
                model, inputs, nodes[valid], drugs[valid], batch_size
            ).sigmoid().cpu().numpy()
            return probabilities, best_epoch, validation
    return probabilities, best_epoch


def _build_model(args, n_unitigs: int, n_amr: int, n_drugs: int, drug_graphs) -> AMRDrugCrossAttentionModel:
    return AMRDrugCrossAttentionModel(
        n_unitigs=n_unitigs,
        n_amr=n_amr,
        n_drugs=n_drugs,
        drug_graphs=drug_graphs,
        d_model=args.d_model,
        n_amr_tokens=args.n_amr_tokens,
        gine_hidden_dim=args.gine_hidden_dim,
        gine_layers=args.gine_layers,
        gine_dropout=args.gine_dropout,
        num_heads=args.num_heads,
        attn_layers=args.attn_layers,
        attn_dropout=args.attn_dropout,
        head_dropout=args.head_dropout,
    )


def run_joint_or_cold(args) -> None:
    """Run joint 10-fold CV or leave-one-antibiotic-out cold-drug evaluation."""
    cold_drug = args.mode == "cold_drug"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRDrugCrossAttn mode={args.mode} on {device} (torch {torch.__version__})", flush=True)
    if device.type == "cpu" and not args.cpu:
        print(
            "WARNING: CUDA is not available in this Python environment (CPU-only torch). "
            "CPU training will be very slow; use a CUDA-enabled Python if available.",
            flush=True,
        )

    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    drug_graphs = build_drug_graphs(all_drugs, load_antibiotic_smiles(all_drugs))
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
    print(f"Loaded {len(ids)} isolates, {len(nodes)} pairs, {len(tasks)} task(s)", flush=True)

    records = []
    model_name = "AMRDrugCrossAttn (cold-drug)" if cold_drug else "AMRDrugCrossAttn (joint)"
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
        model = _build_model(args, len(selected), len(vocabulary), len(all_drugs), drug_graphs).to(device)

        probabilities, epoch = fit_cross_attn(
            model,
            inputs,
            tn,
            td,
            ty,
            partitions,
            len(all_drugs),
            history=base.History(out, model_name, task + 1, stage=args.mode),
            max_epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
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
        print(f"Completed {label_task} (epoch={epoch})", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(out / "folds.csv", index=False)
    summary = frame.groupby(["antibiotic", "model"])[METRICS].mean()
    summary.to_csv(out / "summary.csv")
    overall = summary.groupby(level="model").mean()
    overall.to_csv(out / "overall.csv")
    display = base.save_named_summary(overall, out)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "status": run_status(args.smoke, len(tasks), total_tasks),
                "mode": args.mode,
                "task_numbers": [t + 1 for t in tasks],
                "expected_tasks": total_tasks,
                "device": str(device),
                "split_seed": seed,
                "elapsed_seconds": time.monotonic() - started,
                "overall": overall.to_dict(orient="index"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(display.set_index("model").drop(columns="model_id").round(5).to_string(), flush=True)


def run_two_stage(args) -> None:
    """Run Stage 1 (all drugs) -> Stage 2 (drug branch frozen, per-antibiotic) evaluation."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRDrugCrossAttn mode={args.mode} on {device} (torch {torch.__version__})", flush=True)
    if device.type == "cpu" and not args.cpu:
        print(
            "WARNING: CUDA is not available in this Python environment (CPU-only torch). "
            "CPU training will be very slow; use a CUDA-enabled Python if available.",
            flush=True,
        )

    plans = base.folds()
    labels = pd.concat(
        [pd.Series(y, index=ids, name=drug) for f, drug, _, ids, y, _ in plans if f == 1],
        axis=1,
    ).sort_index(axis=1)
    all_drugs = labels.columns.tolist()
    drug_graphs = build_drug_graphs(all_drugs, load_antibiotic_smiles(all_drugs))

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
    model_name = "AMRDrugCrossAttn"
    path = out / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if (path.exists() and not args.overwrite) else []
    done = {(int(r["fold"]), r["antibiotic"]) for r in records}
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
        model = _build_model(args, len(rows), len(vocabulary), len(all_drugs), drug_graphs).to(device)

        _, stage1_updates = fit_cross_attn(
            model,
            shared_inputs,
            sn,
            sd,
            sy,
            (np.arange(len(s_drugs)), None, None),
            len(all_drugs),
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            fixed_updates=args.stage1_epochs,
            history=base.History(out, model_name, fold, antibiotic, "pretrain"),
        )

        model.freeze_drug_branch()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        test_prob, best_epoch, val_prob = fit_cross_attn(
            model,
            target_inputs,
            target_nodes,
            target_drugs,
            target_labels,
            target_parts,
            len(all_drugs),
            max_epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            return_validation=True,
            history=base.History(out, model_name, fold, antibiotic, "finetune"),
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
            f"AUROC={score['auroc']:.4f} BAcc={score['balanced_accuracy']:.4f} (epoch={best_epoch})",
            flush=True,
        )

    results = pd.DataFrame(records)
    results.groupby(["antibiotic", "model"])[METRICS].agg(["mean", "std"]).to_csv(out / "summary.csv")
    overall = results.groupby("model")[METRICS].mean()
    overall.to_csv(out / "overall.csv")
    display = base.save_named_summary(overall, out)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "status": run_status(args.smoke, len(results), len(plans)),
                "mode": "two_stage",
                "device": str(device),
                "tasks": len(results),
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
    parser.add_argument("--mode", choices=("joint", "cold_drug", "two_stage"), default="joint")
    parser.add_argument("--output", type=Path, help="Explicit mode-specific results directory")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-amr-tokens", type=int, default=4)
    parser.add_argument("--gine-hidden-dim", type=int, default=128)
    parser.add_argument("--gine-layers", type=int, default=3)
    parser.add_argument("--gine-dropout", type=float, default=0.1)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--attn-layers", type=int, default=1)
    parser.add_argument("--attn-dropout", type=float, default=0.1)
    parser.add_argument("--head-dropout", type=float, default=0.25)
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8192)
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
        if args.epochs == 100:
            args.epochs = 3
    args.output = run_output(args, DEFAULT_OUT)
    if args.mode == "two_stage":
        run_two_stage(args)
    else:
        run_joint_or_cold(args)


if __name__ == "__main__":
    main()
