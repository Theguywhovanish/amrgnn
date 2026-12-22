"""Train and evaluate the Heterogeneous GraphSAGE AMR model."""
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
from src.amr_hetero_sage import (  # noqa: E402
    AMRHeteroSAGEModel,
    build_drug_graphs,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    load_antibiotic_smiles,
)

METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
DEFAULT_OUT = base.EXP / "amr_hetero_sage"


def _bipartite_edges(nodes: torch.Tensor, drugs: torch.Tensor, truth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pos = (truth > 0.5).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        empty = torch.empty((2, 0), dtype=torch.long, device=nodes.device)
        return empty, empty
    # Deduplicate (isolate, drug) pairs in bipartite message-passing edges.
    pairs = torch.unique(torch.stack([nodes[pos], drugs[pos]], dim=1), dim=0)
    iso_to_drug = pairs.t().contiguous()
    drug_to_iso = pairs.flip(1).t().contiguous()
    return iso_to_drug, drug_to_iso


def _assert_disjoint_pairs(
    mp_edges: torch.Tensor,
    sup_nodes: torch.Tensor,
    sup_drugs: torch.Tensor,
    n_drugs: int,
) -> None:
    if mp_edges.numel() == 0 or sup_nodes.numel() == 0:
        return
    mp_keys = mp_edges[0] * n_drugs + mp_edges[1]
    sup_keys = sup_nodes * n_drugs + sup_drugs
    if torch.isin(sup_keys, mp_keys).any():
        raise AssertionError("Leakage detected: supervised (isolate, drug) pair present in bipartite message-passing edges")


def fit_hetero_sage(
    model: AMRHeteroSAGEModel,
    inputs: tuple,
    iso_knn: torch.Tensor,
    drug_sim: torch.Tensor,
    drug_sim_weight: torch.Tensor,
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
    history=None,
):
    """Fit AMRHeteroSAGEModel with leak-free per-epoch message-passing/supervision splits."""
    train, valid, test = partitions
    train_t = torch.as_tensor(train, dtype=torch.long, device=truth.device)
    counts = torch.bincount(2 * drugs[train_t] + truth[train_t].long(), minlength=2 * n_drugs)
    observed = counts > 0
    weights = len(train_t) / (observed.sum() * counts.clamp_min(1))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    def make_edge_dicts(mp_idx: torch.Tensor):
        iso_to_drug, drug_to_iso = _bipartite_edges(nodes[mp_idx], drugs[mp_idx], truth[mp_idx])
        edge_index_dict = {
            ("isolate", "knn", "isolate"): iso_knn,
            ("drug", "sim", "drug"): drug_sim,
            ("isolate", "res", "drug"): iso_to_drug,
            ("drug", "rev_res", "isolate"): drug_to_iso,
        }
        edge_weight_dict = {("drug", "sim", "drug"): drug_sim_weight}
        return edge_index_dict, edge_weight_dict

    eval_edges, eval_weights = make_edge_dicts(train_t)
    _assert_disjoint_pairs(eval_edges[("isolate", "res", "drug")], nodes[valid], drugs[valid], n_drugs)
    _assert_disjoint_pairs(eval_edges[("isolate", "res", "drug")], nodes[test], drugs[test], n_drugs)

    # Group training rows by unique (isolate, drug) pair so duplicate measurements of the
    # same pair are never placed on opposite sides of the message-passing/supervision split.
    train_keys = nodes[train_t] * n_drugs + drugs[train_t]
    unique_keys, inverse = torch.unique(train_keys, sorted=True, return_inverse=True)

    best = float("inf")
    best_epoch = 0
    state = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(unique_keys), device=truth.device)
        mid = len(unique_keys) // 2
        if mid == 0:
            halves = ((torch.empty(0, dtype=torch.long, device=truth.device), train_t),)
        else:
            pair_in_first = torch.zeros(len(unique_keys), dtype=torch.bool, device=truth.device)
            pair_in_first[perm[:mid]] = True
            mask_first = pair_in_first[inverse]
            half_a = train_t[mask_first]
            half_b = train_t[~mask_first]
            halves = ((half_a, half_b), (half_b, half_a))
        train_loss, updates = 0.0, 0
        for mp_idx, sup_idx in halves:
            if sup_idx.numel() == 0:
                continue
            train_edges, train_weights = make_edge_dicts(mp_idx)
            _assert_disjoint_pairs(train_edges[("isolate", "res", "drug")], nodes[sup_idx], drugs[sup_idx], n_drugs)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, train_edges, nodes[sup_idx], drugs[sup_idx], train_weights)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits,
                truth[sup_idx],
                weight=weights[2 * drugs[sup_idx] + truth[sup_idx].long()],
            )
            loss.backward()
            if history is not None:
                train_loss += loss.detach() * (len(sup_idx) / len(train_t))
                updates += 1
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(inputs, eval_edges, nodes[valid], drugs[valid], eval_weights)
            score = nn.functional.binary_cross_entropy_with_logits(
                val_logits,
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
                           probability=val_logits.sigmoid(), val_loss=score, best_epoch=best_epoch)
        if epoch == 1 or epoch % 10 == 0:
            print(f"  epoch {epoch}/{max_epochs} val_loss={score:.4f} best={best:.4f} (best_epoch={best_epoch})", flush=True)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        probabilities = model.predict_proba(
            inputs, eval_edges, nodes[test], drugs[test], eval_weights
        ).cpu().numpy()
    return probabilities, best_epoch


def run(args) -> None:
    cold_drug = args.mode == "cold_drug"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRHeteroSAGE mode={args.mode} on {device} (torch {torch.__version__})", flush=True)
    if device.type == "cpu" and not args.cpu:
        print(
            "WARNING: CUDA is not available in this Python environment (CPU-only torch). "
            "Use a CUDA-enabled Python if available.",
            flush=True,
        )

    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    smiles = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles)
    drug_sim, drug_sim_weight = build_drug_similarity_graph(all_drugs, smiles, top_k=args.drug_top_k)
    drug_sim = drug_sim.to(device)
    drug_sim_weight = drug_sim_weight.to(device)

    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    seed, membership = joint.make_folds(labels, nodes, drugs, truth)
    pd.DataFrame({"id": ids, "test_fold": membership + 1}).to_csv(out / "splits.csv", index=False)

    graph_frames = base.load_graphs()
    graphs = [
        base.normalized_adjacency(g.loc[ids, ids].to_numpy()).to(device)
        for g in graph_frames
    ]
    iso_knn = build_isolate_knn_graph(
        [g.loc[ids, ids].to_numpy() for g in graph_frames],
        top_k=args.iso_top_k,
    ).to(device)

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
    model_name = "AMRHeteroSAGE (cold-drug)" if cold_drug else "AMRHeteroSAGE (joint)"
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
        model = AMRHeteroSAGEModel(
            n_unitigs=len(selected),
            n_amr=len(vocabulary),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            hidden_dim=args.hidden_dim,
            sage_layers=args.sage_layers,
            sage_dropout=args.sage_dropout,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            decoder_dropout=args.decoder_dropout,
        ).to(device)

        probabilities, epoch = fit_hetero_sage(
            model,
            inputs,
            iso_knn,
            drug_sim,
            drug_sim_weight,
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
                "evaluation_scope": (
                    "unseen_drug_with_structure_similarity"
                    if cold_drug
                    else "unseen_isolates_transductive_knn"
                ),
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("joint", "cold_drug", "two_stage"), default="joint")
    parser.add_argument("--output", type=Path, help="Explicit mode-specific results directory")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--sage-layers", type=int, default=2)
    parser.add_argument("--sage-dropout", type=float, default=0.2)
    parser.add_argument("--iso-top-k", type=int, default=10)
    parser.add_argument("--drug-top-k", type=int, default=4)
    parser.add_argument("--gine-hidden-dim", type=int, default=128)
    parser.add_argument("--gine-layers", type=int, default=3)
    parser.add_argument("--gine-dropout", type=float, default=0.1)
    parser.add_argument("--decoder-dropout", type=float, default=0.25)
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--drugs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser


def run_two_stage(args) -> None:
    """Stage 1 joint pretraining (no res edges) -> Stage 2 frozen drug branch per-antibiotic fine-tuning."""
    from run_m4_transfer import partition_graphs

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRHeteroSAGE mode=two_stage on {device} (torch {torch.__version__})", flush=True)

    plans = base.folds()
    labels = pd.concat(
        [pd.Series(y, index=ids, name=drug) for f, drug, _, ids, y, _ in plans if f == 1],
        axis=1,
    ).sort_index(axis=1)
    all_drugs = labels.columns.tolist()
    smiles = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles)
    drug_sim, drug_sim_w = build_drug_similarity_graph(all_drugs, smiles, top_k=args.drug_top_k)
    drug_sim, drug_sim_w = drug_sim.to(device), drug_sim_w.to(device)

    sel_folds = set(args.folds) if args.folds else ({1} if args.smoke else None)
    sel_drugs = set(args.drugs) if args.drugs else ({"Ceftriaxone", "Ciprofloxacin", "Gentamicin"} if args.smoke else None)
    active = [p for p in plans if (sel_folds is None or p[0] in sel_folds) and (sel_drugs is None or p[1] in sel_drugs)]

    frames, calls = base.load_graphs(), base.read_calls()
    packed, lookup = load_unitig_memmap()
    model_name = "AMRHeteroSAGE (two-stage)"
    path = out / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() and not args.smoke else []
    done = {(int(r["fold"]), r["antibiotic"]) for r in records}
    started = time.monotonic()
    empty_bip = torch.empty((2, 0), dtype=torch.long, device=device)

    for idx_plan, (fold, antibiotic, split, ids, truth, rows) in enumerate(active, 1):
        if (fold, antibiotic) in done:
            continue
        tr_ids = split["train"]
        tr_end = len(tr_ids)
        te_start = tr_end + len(split["validation"])
        part = np.repeat([0, 1, 2], [tr_end, te_start - tr_end, len(ids) - te_start])
        cols = np.array([lookup[i] for i in ids])
        bits = (packed[rows[:, None], cols // 8] >> (cols % 8)) & 1
        vocab = base.fit_vocabulary(calls, tr_ids)
        feats = torch.tensor(bits.T.copy(), dtype=torch.float32, device=device)
        ann = torch.from_numpy(base.encode(calls, ids, vocab)).to(device)

        sh_vals = labels.loc[tr_ids].to_numpy()
        sn, sd = np.where(np.isfinite(sh_vals))
        sh_graphs = [base.normalized_adjacency(f.loc[tr_ids, tr_ids].to_numpy()).to(device) for f in frames]
        sh_knn = build_isolate_knn_graph([f.loc[tr_ids, tr_ids].to_numpy() for f in frames], top_k=args.iso_top_k).to(device)
        sh_inputs = (feats[:tr_end], sh_graphs, ann[:tr_end])
        sh_edges = {
            ("isolate", "knn", "isolate"): sh_knn,
            ("drug", "sim", "drug"): drug_sim,
            ("isolate", "res", "drug"): empty_bip,
            ("drug", "rev_res", "isolate"): empty_bip,
        }
        sh_w = {("drug", "sim", "drug"): drug_sim_w}
        sn_t, sd_t, sy_t = (torch.as_tensor(v, device=device) for v in (sn, sd, sh_vals[sn, sd].astype(np.float32)))

        seed = 422 + fold
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = AMRHeteroSAGEModel(
            n_unitigs=len(rows),
            n_amr=len(vocab),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            hidden_dim=args.hidden_dim,
            sage_layers=args.sage_layers,
            sage_dropout=args.sage_dropout,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            decoder_dropout=args.decoder_dropout,
        ).to(device)

        counts1 = torch.bincount(2 * sd_t + sy_t.long(), minlength=2 * len(all_drugs))
        w1 = len(sd_t) / ((counts1 > 0).sum() * counts1.clamp_min(1))
        opt1 = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        h1 = base.History(out, model_name, fold, target=antibiotic, stage="stage1", layout="standard")
        for ep1 in range(1, args.stage1_epochs + 1):
            t_ep = time.monotonic()
            model.train()
            opt1.zero_grad(set_to_none=True)
            lg = model(sh_inputs, sh_edges, sn_t, sd_t, sh_w)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, sy_t, weight=w1[2 * sd_t + sy_t.long()])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt1.step()
            h1.record(
                ep1, loss.detach(), updates=1,
                train_n=len(sd_t), epoch_seconds=time.monotonic() - t_ep,
                lr=opt1.param_groups[0]["lr"],
            )
        h1.finish(args.stage1_epochs)

        model.freeze_drug_branch()
        tg_graphs = partition_graphs(frames, ids, part, device)
        raw_tg = [f.loc[ids, ids].to_numpy(copy=True) for f in frames]
        cross = part[:, None] != part[None, :]
        for mat in raw_tg:
            mat[cross] = 0
        tg_knn = build_isolate_knn_graph(raw_tg, top_k=args.iso_top_k).to(device)
        tg_edges = {
            ("isolate", "knn", "isolate"): tg_knn,
            ("drug", "sim", "drug"): drug_sim,
            ("isolate", "res", "drug"): empty_bip,
            ("drug", "rev_res", "isolate"): empty_bip,
        }
        tg_inputs = (feats, tg_graphs, ann)
        t_nodes = torch.arange(len(ids), device=device)
        t_drugs = torch.full_like(t_nodes, labels.columns.get_loc(antibiotic))
        t_y = torch.tensor(truth, dtype=torch.float32, device=device)
        tr_i, va_i, te_i = tuple(np.flatnonzero(part == p) for p in range(3))
        counts2 = torch.bincount(t_y[tr_i].long(), minlength=2)
        w2 = len(tr_i) / (2.0 * counts2.clamp_min(1))
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt2 = torch.optim.Adam(trainable, lr=args.lr, weight_decay=args.weight_decay)

        h2 = base.History(out, model_name, fold, target=antibiotic, stage="stage2", layout="standard")
        best_loss, best_ep, best_state = float("inf"), 0, None
        stop_ep = 0
        for ep in range(1, args.epochs + 1):
            t_ep = time.monotonic()
            stop_ep = ep
            model.train()
            opt2.zero_grad(set_to_none=True)
            lg = model(tg_inputs, tg_edges, t_nodes[tr_i], t_drugs[tr_i], sh_w)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, t_y[tr_i], weight=w2[t_y[tr_i].long()])
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
            opt2.step()
            model.eval()
            with torch.no_grad():
                vlg = model(tg_inputs, tg_edges, t_nodes[va_i], t_drugs[va_i], sh_w)
                vloss = float(nn.functional.binary_cross_entropy_with_logits(vlg, t_y[va_i], weight=w2[t_y[va_i].long()]).item())
            if vloss < best_loss:
                best_loss, best_ep, best_state = vloss, ep, copy.deepcopy(model.state_dict())
            h2.record(
                ep, loss.detach(), updates=1, y=t_y[va_i], probability=vlg.sigmoid(),
                val_loss=vloss, best_epoch=best_ep,
                train_n=len(tr_i), epoch_seconds=time.monotonic() - t_ep,
                lr=opt2.param_groups[0]["lr"],
            )
            if ep - best_ep >= args.patience:
                break
        h2.finish(stop_ep)

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            p_val = model.predict_proba(tg_inputs, tg_edges, t_nodes[va_i], t_drugs[va_i], sh_w).cpu().numpy()
            p_test = model.predict_proba(tg_inputs, tg_edges, t_nodes[te_i], t_drugs[te_i], sh_w).cpu().numpy()
        score = base.metrics(truth[te_i], p_test)
        folder = out / f"fold_{fold:02d}" / antibiotic
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": split["test"], "label": truth[te_i], model_name: p_test}).to_csv(folder / "predictions.csv", index=False)
        pd.DataFrame({"id": split["validation"], "label": truth[va_i], model_name: p_val}).to_csv(folder / "validation.csv", index=False)
        records.append(dict(fold=fold, antibiotic=antibiotic, model=model_name, stage1_updates=args.stage1_epochs, best_epoch=best_ep, vme=1.0 - score["resistant_recall"], me=1.0 - score["specificity"], **score))
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
        print(f"[{idx_plan}/{len(active)}] fold={fold} {antibiotic}: AUROC={score['auroc']:.4f} BAcc={score['balanced_accuracy']:.4f} (ep={best_ep})", flush=True)

    df = pd.DataFrame(records)
    df.groupby(["antibiotic", "model"])[METRICS].agg(["mean", "std"]).to_csv(out / "summary.csv")
    overall = df.groupby("model")[METRICS].mean()
    overall.to_csv(out / "overall.csv")
    (out / "manifest.json").write_text(json.dumps({"status": "smoke_complete" if args.smoke else "complete", "mode": "two_stage", "use_res_edges": False, "device": str(device), "tasks": len(df), "elapsed_seconds": time.monotonic() - started, "overall": overall.to_dict(orient="index")}, indent=2), encoding="utf-8")
    print(overall.round(5).to_string(), flush=True)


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
        run(args)


if __name__ == "__main__":
    main()
