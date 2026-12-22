"""Train and evaluate Model C (HeteroGraphSAGE context + bidirectional cross-attention)."""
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
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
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
from src.amr_model_c import (  # noqa: E402
    AMRModelC,
    build_drug_graphs,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    load_antibiotic_smiles,
)

METRICS = ("auroc", "pr_auc_ap", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me", "brier")
DEFAULT_OUT = base.EXP / "amr_model_c"


def _tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresh = roc_curve(y, p, drop_intermediate=False)
    cutoffs = np.nextafter(thresh.astype(np.float64), -np.inf)
    bacc = 0.5 * (tpr + (1.0 - fpr))
    return float(cutoffs[int(np.argmax(bacc))])


def _macro_auroc(y: np.ndarray, d: np.ndarray, p: np.ndarray) -> float:
    vals = []
    for di in np.unique(d):
        m = d == di
        if len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals))


def _decode_in_chunks(
    model: AMRModelC,
    ctx: dict[str, torch.Tensor],
    nodes: torch.Tensor,
    drugs: torch.Tensor,
    chunk_size: int | None,
) -> torch.Tensor:
    if not chunk_size or len(nodes) <= chunk_size:
        return model.decode_pairs(ctx, nodes, drugs)
    return torch.cat(
        [
            model.decode_pairs(ctx, nodes[s : s + chunk_size], drugs[s : s + chunk_size])
            for s in range(0, len(nodes), chunk_size)
        ],
        dim=0,
    )


def fit_model_c(
    model: AMRModelC,
    inputs: tuple,
    edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    edge_weight_dict: dict[tuple[str, str, str], torch.Tensor],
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
    chunk_size: int = 8192,
    history=None,
):
    """Fit AMRModelC with full-graph context encoding once per epoch and chunked pair decoding.

    Checkpoints are selected on validation macro AUROC (matching the v2 benchmark protocol).
    """
    train, valid, test = partitions
    train_t = torch.as_tensor(train, dtype=torch.long, device=truth.device)
    valid_t = torch.as_tensor(valid, dtype=torch.long, device=truth.device)
    test_t = torch.as_tensor(test, dtype=torch.long, device=truth.device)

    counts = torch.bincount(2 * drugs[train_t] + truth[train_t].long(), minlength=2 * n_drugs)
    observed = counts > 0
    weights = len(train_t) / (observed.sum() * counts.clamp_min(1))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    y_val_np = truth[valid_t].cpu().numpy()
    d_val_np = drugs[valid_t].cpu().numpy()

    best_auc = -1.0
    best_epoch = 0
    state = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # Encode full-graph isolate, atom, and HeteroGraphSAGE context once per step
        ctx = model.encode_context(inputs, edge_index_dict, edge_weight_dict)
        if not chunk_size or len(train_t) <= chunk_size:
            logits = model.decode_pairs(ctx, nodes[train_t], drugs[train_t])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits,
                truth[train_t],
                weight=weights[2 * drugs[train_t] + truth[train_t].long()],
            )
            loss.backward()
            train_loss = loss.detach()
        else:
            # Accumulate exact full-batch gradient across chunks while sharing one graph pass
            n_total = float(len(train_t))
            train_loss = 0.0
            # Detach context to accumulate chunk gradients into ctx tensors, then backprop once
            ctx_leaf = {
                k: (v.detach().requires_grad_(True) if v.is_floating_point() else v)
                for k, v in ctx.items()
            }
            for start in range(0, len(train_t), chunk_size):
                b_idx = train_t[start : start + chunk_size]
                logits = model.decode_pairs(ctx_leaf, nodes[b_idx], drugs[b_idx])
                chunk_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits,
                    truth[b_idx],
                    weight=weights[2 * drugs[b_idx] + truth[b_idx].long()],
                    reduction="sum",
                ) / n_total
                chunk_loss.backward()
                if history is not None:
                    # Each chunk was already divided by the full training count.
                    train_loss += chunk_loss.detach()
            grad_tensors = [ctx[k] for k in ctx if ctx[k].is_floating_point() and ctx_leaf[k].grad is not None]
            grads = [ctx_leaf[k].grad for k in ctx if ctx[k].is_floating_point() and ctx_leaf[k].grad is not None]
            torch.autograd.backward(grad_tensors, grads)

        nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_ctx = model.encode_context(inputs, edge_index_dict, edge_weight_dict)
            p_val = _decode_in_chunks(model, val_ctx, nodes[valid_t], drugs[valid_t], chunk_size).sigmoid().cpu().numpy()
        val_auc = _macro_auroc(y_val_np, d_val_np, p_val)
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            state = copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, y=y_val_np, probability=p_val,
                           macro_auroc=val_auc, best_epoch=best_epoch)
        if epoch == 1 or epoch % 10 == 0:
            print(f"  epoch {epoch}/{max_epochs} val_macro_auroc={val_auc:.4f} best={best_auc:.4f} (best_epoch={best_epoch})", flush=True)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        eval_ctx = model.encode_context(inputs, edge_index_dict, edge_weight_dict)
        p_val = _decode_in_chunks(model, eval_ctx, nodes[valid_t], drugs[valid_t], chunk_size).sigmoid().cpu().numpy()
        p_test = _decode_in_chunks(model, eval_ctx, nodes[test_t], drugs[test_t], chunk_size).sigmoid().cpu().numpy()
    return p_test, p_val, best_epoch


def _pair_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p > threshold).astype(int)
    pos = y == 1
    neg = y == 0
    rec = float((pred[pos] == 1).mean()) if pos.any() else 0.0
    spec = float((pred[neg] == 0).mean()) if neg.any() else 0.0
    return {
        "auroc": float(roc_auc_score(y, p)),
        "pr_auc_ap": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "resistant_f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "vme": 1.0 - rec,
        "me": 1.0 - spec,
        "brier": float(brier_score_loss(y, p)),
    }


def run(args) -> None:
    cold_drug = args.mode == "cold_drug"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRModelC mode={args.mode} on {device} (torch {torch.__version__})", flush=True)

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
    graphs = [base.normalized_adjacency(g.loc[ids, ids].to_numpy()).to(device) for g in graph_frames]
    iso_knn = build_isolate_knn_graph(
        [g.loc[ids, ids].to_numpy() for g in graph_frames],
        top_k=args.iso_top_k,
    ).to(device)

    # No phenotype (res/rev_res) edges by default to avoid train/eval edge-distribution mismatch.
    edge_index_dict = {
        ("isolate", "knn", "isolate"): iso_knn,
        ("drug", "sim", "drug"): drug_sim,
    }
    edge_weight_dict = {("drug", "sim", "drug"): drug_sim_weight}

    calls = base.read_calls()
    packed, lookup = load_unitig_memmap()
    cols = np.array([lookup[ident] for ident in ids])
    candidates = np.sort(np.random.default_rng(422).choice(len(packed), 16384, replace=False))
    bits = (packed[candidates[:, None], cols // 8] >> (cols % 8)) & 1
    tn, td, ty = (torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32)))

    total_tasks = len(all_drugs) if cold_drug else 10
    tasks = task_indices(total_tasks, args.folds, args.smoke)
    print(f"Loaded {len(ids)} isolates, {len(nodes)} pairs, {len(tasks)} task(s)", flush=True)

    records = []
    model_name = "AMRModelC (cold-drug)" if cold_drug else "AMRModelC (joint)"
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
        model = AMRModelC(
            n_unitigs=len(selected),
            n_amr=len(vocabulary),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            d_model=args.d_model,
            n_amr_tokens=args.n_amr_tokens,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            sage_hidden_dim=args.sage_hidden_dim,
            sage_layers=args.sage_layers,
            sage_dropout=args.sage_dropout,
            num_heads=args.num_heads,
            attn_layers=args.attn_layers,
            attn_dropout=args.attn_dropout,
            head_dropout=args.head_dropout,
        ).to(device)

        p_test, p_val, best_epoch = fit_model_c(
            model,
            inputs,
            edge_index_dict,
            edge_weight_dict,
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
            chunk_size=args.chunk_size,
        )
        t_val = _tune_threshold(truth[partitions[1]], p_val)
        test_idx = partitions[2]
        for drug_idx, drug_name in enumerate(all_drugs):
            mask = drugs[test_idx] == drug_idx
            if not mask.any():
                continue
            sc_05 = _pair_metrics(truth[test_idx][mask], p_test[mask], 0.5)
            sc_vt = _pair_metrics(truth[test_idx][mask], p_test[mask], t_val)
            records.append(
                dict(
                    fold=task + 1,
                    antibiotic=drug_name,
                    model=model_name,
                    best_epoch=best_epoch,
                    val_thresh=t_val,
                    test_n=int(mask.sum()),
                    bacc_val_thresh=sc_vt["balanced_accuracy"],
                    mcc_val_thresh=sc_vt["mcc"],
                    **sc_05,
                )
            )
        pd.DataFrame(
            {
                "id": labels.index[nodes[test_idx]],
                "drug": labels.columns[drugs[test_idx]],
                "label": truth[test_idx],
                "probability": p_test,
            }
        ).to_csv(out / f"task_{task + 1:02d}_predictions.csv", index=False)
        label_task = all_drugs[task] if cold_drug else f"fold {task + 1}/10"
        print(f"Completed {label_task} (best_epoch={best_epoch}, val_thresh={t_val:.4f})", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(out / "folds.csv", index=False)
    cols_summary = [*METRICS, "bacc_val_thresh", "mcc_val_thresh"]
    summary = frame.groupby(["antibiotic", "model"])[cols_summary].mean()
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
                "use_res_edges": False,
                "selection_metric": "val_macro_auroc",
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
    parser.add_argument("--sage-hidden-dim", type=int, default=128)
    parser.add_argument("--sage-layers", type=int, default=2)
    parser.add_argument("--sage-dropout", type=float, default=0.2)
    parser.add_argument("--iso-top-k", type=int, default=10)
    parser.add_argument("--drug-top-k", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--attn-layers", type=int, default=1)
    parser.add_argument("--attn-dropout", type=float, default=0.1)
    parser.add_argument("--head-dropout", type=float, default=0.25)
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--drugs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser


def run_two_stage(args) -> None:
    """Stage 1 joint Model C pretraining -> Stage 2 frozen drug branch per-antibiotic fine-tuning."""
    from run_m4_transfer import partition_graphs

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting AMRModelC mode=two_stage on {device} (torch {torch.__version__})", flush=True)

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
    model_name = "AMRModelC (two-stage)"
    path = out / "fold_metrics.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() and not args.smoke else []
    done = {(int(r["fold"]), r["antibiotic"]) for r in records}
    started = time.monotonic()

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
        sh_edges = {("isolate", "knn", "isolate"): sh_knn, ("drug", "sim", "drug"): drug_sim}
        sh_w = {("drug", "sim", "drug"): drug_sim_w}
        sn_t, sd_t, sy_t = (torch.as_tensor(v, device=device) for v in (sn, sd, sh_vals[sn, sd].astype(np.float32)))

        seed = 422 + fold
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = AMRModelC(
            n_unitigs=len(rows),
            n_amr=len(vocab),
            n_drugs=len(all_drugs),
            drug_graphs=drug_graphs,
            d_model=args.d_model,
            n_amr_tokens=args.n_amr_tokens,
            gine_hidden_dim=args.gine_hidden_dim,
            gine_layers=args.gine_layers,
            gine_dropout=args.gine_dropout,
            sage_hidden_dim=args.sage_hidden_dim,
            sage_layers=args.sage_layers,
            sage_dropout=args.sage_dropout,
            num_heads=args.num_heads,
            attn_layers=args.attn_layers,
            attn_dropout=args.attn_dropout,
            head_dropout=args.head_dropout,
        ).to(device)

        counts1 = torch.bincount(2 * sd_t + sy_t.long(), minlength=2 * len(all_drugs))
        w1 = len(sd_t) / ((counts1 > 0).sum() * counts1.clamp_min(1))
        opt1 = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        h1 = base.History(out, model_name, fold, target=antibiotic, stage="stage1", layout="standard")
        for ep1 in range(1, args.stage1_epochs + 1):
            t_ep = time.monotonic()
            model.train()
            opt1.zero_grad(set_to_none=True)
            ctx = model.encode_context(sh_inputs, sh_edges, sh_w)
            n_total = float(len(sd_t))
            tr_loss1 = 0.0
            ctx_leaf = {k: (v.detach().requires_grad_(True) if v.is_floating_point() else v) for k, v in ctx.items()}
            for start in range(0, len(sd_t), args.chunk_size):
                end = start + args.chunk_size
                lg = model.decode_pairs(ctx_leaf, sn_t[start:end], sd_t[start:end])
                closs = nn.functional.binary_cross_entropy_with_logits(
                    lg, sy_t[start:end], weight=w1[2 * sd_t[start:end] + sy_t[start:end].long()], reduction="sum"
                ) / n_total
                closs.backward()
                tr_loss1 += float(closs.detach().item())
            gt = [ctx[k] for k in ctx if ctx[k].is_floating_point() and ctx_leaf[k].grad is not None]
            gs = [ctx_leaf[k].grad for k in ctx if ctx[k].is_floating_point() and ctx_leaf[k].grad is not None]
            torch.autograd.backward(gt, gs)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt1.step()
            h1.record(
                ep1, tr_loss1, updates=1,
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
        tg_edges = {("isolate", "knn", "isolate"): tg_knn, ("drug", "sim", "drug"): drug_sim}
        tg_inputs = (feats, tg_graphs, ann)
        t_nodes = torch.arange(len(ids), device=device)
        t_drugs = torch.full_like(t_nodes, labels.columns.get_loc(antibiotic))
        t_y = torch.tensor(truth, dtype=torch.float32, device=device)
        t_parts = tuple(np.flatnonzero(part == p) for p in range(3))

        h2 = base.History(out, model_name, fold, target=antibiotic, stage="stage2", layout="standard")
        p_test, p_val, best_ep = fit_model_c(
            model,
            tg_inputs,
            tg_edges,
            sh_w,
            t_nodes,
            t_drugs,
            t_y,
            t_parts,
            len(all_drugs),
            history=h2,
            max_epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            chunk_size=args.chunk_size,
        )
        h2.finish(h2.last_epoch)
        t_val = _tune_threshold(truth[t_parts[1]], p_val)
        sc_05 = _pair_metrics(truth[t_parts[2]], p_test, 0.5)
        sc_vt = _pair_metrics(truth[t_parts[2]], p_test, t_val)
        folder = out / f"fold_{fold:02d}" / antibiotic
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": split["test"], "label": truth[t_parts[2]], model_name: p_test}).to_csv(folder / "predictions.csv", index=False)
        pd.DataFrame({"id": split["validation"], "label": truth[t_parts[1]], model_name: p_val}).to_csv(folder / "validation.csv", index=False)
        records.append(dict(fold=fold, antibiotic=antibiotic, model=model_name, stage1_updates=args.stage1_epochs, best_epoch=best_ep, val_thresh=t_val, test_n=len(t_parts[2]), bacc_val_thresh=sc_vt["balanced_accuracy"], mcc_val_thresh=sc_vt["mcc"], **sc_05))
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
        print(f"[{idx_plan}/{len(active)}] fold={fold} {antibiotic}: AUROC={sc_05['auroc']:.4f} BAcc={sc_05['balanced_accuracy']:.4f} (ep={best_ep})", flush=True)

    df = pd.DataFrame(records)
    cols_summary = [*METRICS, "bacc_val_thresh", "mcc_val_thresh"]
    df.groupby(["antibiotic", "model"])[cols_summary].agg(["mean", "std"]).to_csv(out / "summary.csv")
    overall = df.groupby("model")[cols_summary].mean()
    overall.to_csv(out / "overall.csv")
    (out / "manifest.json").write_text(json.dumps({"status": "smoke_complete" if args.smoke else "complete", "mode": "two_stage", "use_res_edges": False, "selection_metric": "val_macro_auroc", "device": str(device), "tasks": len(df), "elapsed_seconds": time.monotonic() - started, "overall": overall.to_dict(orient="index")}, indent=2), encoding="utf-8")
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
