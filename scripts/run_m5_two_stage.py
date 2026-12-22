"""Two-stage SMILES CNN (M5) runner: Stage 1 joint all drugs -> Stage 2 frozen SMILES branch."""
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

import run_matched_five as base  # noqa: E402
import run_m4_joint_id as joint  # noqa: E402
from experiment_history import History  # noqa: E402
from model_names import save_named_summary  # noqa: E402
from run_amr_drug_film import load_unitig_memmap  # noqa: E402
from run_m4_transfer import partition_graphs  # noqa: E402
from run_m5_joint_smiles import make_model as make_m5_model  # noqa: E402

METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
DEFAULT_OUT = base.EXP / "m5_two_stage"


def _fit_m5(
    model,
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
    fixed_updates: int | None = None,
    return_validation: bool = False,
    history=None,
):
    train, valid, test = partitions
    counts = torch.bincount(2 * drugs[train] + truth[train].long(), minlength=2 * n_drugs)
    weights = len(train) / ((counts > 0).sum() * counts.clamp_min(1))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    def loss_fn(part):
        logits = model(inputs, nodes[part], drugs[part], True)
        return nn.functional.binary_cross_entropy_with_logits(
            logits, truth[part], weight=weights[2 * drugs[part] + truth[part].long()]
        )

    best, best_ep, state = float("inf"), 0, None
    total = max_epochs if fixed_updates is None else fixed_updates
    for ep in range(1, total + 1):
        started_epoch = time.monotonic()
        model.train()
        if not next(model.drug.parameters()).requires_grad:
            model.drug.eval()
        optimizer.zero_grad(set_to_none=True)
        train_loss = loss_fn(train)
        train_loss.backward()
        nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
        optimizer.step()
        if fixed_updates is not None:
            if history is not None:
                history.record(ep, train_loss.detach(), train_n=len(train),
                               epoch_seconds=time.monotonic() - started_epoch, lr=lr)
            continue
        model.eval()
        with torch.no_grad():
            score = float(loss_fn(valid).item())
        if score < best:
            best, best_ep, state = score, ep, copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(ep, train_loss.detach(), val_loss=score, best_epoch=best_ep,
                           train_n=len(train), epoch_seconds=time.monotonic() - started_epoch, lr=lr)
        if ep - best_ep >= patience:
            break

    if history is not None:
        history.finish()
    if fixed_updates is not None:
        model.eval()
        return None, fixed_updates

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        p_test = model(inputs, nodes[test], drugs[test], True).sigmoid().cpu().numpy()
        if return_validation:
            p_val = model(inputs, nodes[valid], drugs[valid], True).sigmoid().cpu().numpy()
            return p_test, best_ep, p_val
    return p_test, best_ep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--drugs", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        if args.stage1_epochs == 100:
            args.stage1_epochs = 3
        if args.epochs == 100:
            args.epochs = 3
        if args.output == DEFAULT_OUT:
            args.output = base.EXP / "m5_two_stage_smoke"

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting M5 two_stage on {device} (torch {torch.__version__})", flush=True)

    plans = base.folds()
    labels = pd.concat(
        [pd.Series(y, index=ids, name=drug) for f, drug, _, ids, y, _ in plans if f == 1],
        axis=1,
    ).sort_index(axis=1)
    all_drugs = labels.columns.tolist()

    sel_folds = set(args.folds) if args.folds else ({1} if args.smoke else None)
    sel_drugs = set(args.drugs) if args.drugs else ({"Ceftriaxone", "Ciprofloxacin", "Gentamicin"} if args.smoke else None)
    active = [p for p in plans if (sel_folds is None or p[0] in sel_folds) and (sel_drugs is None or p[1] in sel_drugs)]

    frames, calls = base.load_graphs(), base.read_calls()
    packed, lookup = load_unitig_memmap()
    model_name = "M5 (two-stage)"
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
        sh_inputs = (feats[:tr_end], sh_graphs, ann[:tr_end])
        sn_t, sd_t, sy_t = (torch.as_tensor(v, device=device) for v in (sn, sd, sh_vals[sn, sd].astype(np.float32)))

        seed = 422 + fold
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = make_m5_model(len(rows), len(vocab), all_drugs).to(device)

        # Stage 1: joint pretraining across all 18 drugs
        _fit_m5(
            model, sh_inputs, sn_t, sd_t, sy_t, (np.arange(len(sd_t)), None, None),
            len(all_drugs), lr=args.lr, weight_decay=args.weight_decay, fixed_updates=args.stage1_epochs,
            history=History(out, model_name, fold, antibiotic, "stage1", layout="standard"),
        )

        # Stage 2: freeze SMILES CNN drug branch and fine-tune per antibiotic
        for p in model.drug.parameters():
            p.requires_grad_(False)
        model.drug.eval()
        tg_inputs = (feats, partition_graphs(frames, ids, part, device), ann)
        t_nodes = torch.arange(len(ids), device=device)
        t_drugs = torch.full_like(t_nodes, labels.columns.get_loc(antibiotic))
        t_y = torch.tensor(truth, dtype=torch.float32, device=device)
        t_parts = tuple(np.flatnonzero(part == p) for p in range(3))

        p_test, best_ep, p_val = _fit_m5(
            model, tg_inputs, t_nodes, t_drugs, t_y, t_parts,
            len(all_drugs), max_epochs=args.epochs, patience=args.patience,
            lr=args.lr, weight_decay=args.weight_decay, return_validation=True,
            history=History(out, model_name, fold, antibiotic, "stage2", layout="standard"),
        )
        score = base.metrics(truth[t_parts[2]], p_test)
        folder = out / f"fold_{fold:02d}" / antibiotic
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": split["test"], "label": truth[t_parts[2]], model_name: p_test}).to_csv(folder / "predictions.csv", index=False)
        pd.DataFrame({"id": split["validation"], "label": truth[t_parts[1]], model_name: p_val}).to_csv(folder / "validation.csv", index=False)
        records.append(dict(fold=fold, antibiotic=antibiotic, model=model_name, stage1_updates=args.stage1_epochs, best_epoch=best_ep, vme=1.0 - score["resistant_recall"], me=1.0 - score["specificity"], **score))
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(tmp, index=False)
        tmp.replace(path)
        print(f"[{idx_plan}/{len(active)}] fold={fold} {antibiotic}: AUROC={score['auroc']:.4f} BAcc={score['balanced_accuracy']:.4f} (ep={best_ep})", flush=True)

    df = pd.DataFrame(records)
    df.groupby(["antibiotic", "model"])[METRICS].agg(["mean", "std"]).to_csv(out / "summary.csv")
    overall = df.groupby("model")[METRICS].mean()
    overall.to_csv(out / "overall.csv")
    (out / "manifest.json").write_text(json.dumps({"status": "smoke_complete" if args.smoke else "complete", "mode": "two_stage", "device": str(device), "tasks": len(df), "elapsed_seconds": time.monotonic() - started, "overall": overall.to_dict(orient="index")}, indent=2), encoding="utf-8")
    print(overall.round(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
