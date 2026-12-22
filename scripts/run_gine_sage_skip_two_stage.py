"""Two-stage GINE + GraphSAGE + Skip (20c_GINE_Skip) runner."""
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
from experiment_history import History  # noqa: E402
from model_names import save_named_summary  # noqa: E402
from run_amr_drug_film import load_unitig_memmap  # noqa: E402
from run_m4_transfer import partition_graphs  # noqa: E402
from run_structure_benchmark import NoRes20cModel  # noqa: E402
from src.amr_drug_film import build_drug_graphs, load_antibiotic_smiles  # noqa: E402
from src.amr_hetero_sage import build_drug_similarity_graph, build_isolate_knn_graph  # noqa: E402

METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
DEFAULT_OUT = base.EXP / "gine_sage_skip_two_stage"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--iso-top-k", type=int, default=10)
    parser.add_argument("--drug-top-k", type=int, default=4)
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
            args.output = base.EXP / "gine_sage_skip_two_stage_smoke"

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"Starting 20c_GINE_Skip two_stage on {device} (torch {torch.__version__})", flush=True)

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
    model_name = "20c_GINE_Skip (two-stage)"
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
        sn_t, sd_t, sy_t = (torch.as_tensor(v, device=device) for v in (sn, sd, sh_vals[sn, sd].astype(np.float32)))

        seed = 422 + fold
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = NoRes20cModel(len(rows), len(vocab), len(all_drugs), drug_graphs, sh_knn, drug_sim, drug_sim_w, hidden_dim=args.hidden_dim).to(device)

        # Stage 1: joint pretraining across all 18 drugs
        counts1 = torch.bincount(2 * sd_t + sy_t.long(), minlength=2 * len(all_drugs))
        w1 = len(sd_t) / ((counts1 > 0).sum() * counts1.clamp_min(1))
        opt1 = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        h1 = History(out, model_name, fold, antibiotic, "stage1", layout="standard")
        for ep1 in range(1, args.stage1_epochs + 1):
            started_epoch = time.monotonic()
            model.train()
            opt1.zero_grad(set_to_none=True)
            lg = model(sh_inputs, sn_t, sd_t)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, sy_t, weight=w1[2 * sd_t + sy_t.long()])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt1.step()
            h1.record(ep1, loss.detach(), train_n=len(sd_t), lr=args.lr,
                      epoch_seconds=time.monotonic() - started_epoch)
        h1.finish()

        # Stage 2: freeze drug GINE + projection, swap in partitioned iso_knn, fine-tune per antibiotic
        for module in (model.core.drug_gine, model.core.drug_proj):
            for p in module.parameters():
                p.requires_grad_(False)
            module.eval()
        raw_tg = [f.loc[ids, ids].to_numpy(copy=True) for f in frames]
        cross = part[:, None] != part[None, :]
        for mat in raw_tg:
            mat[cross] = 0
        tg_knn = build_isolate_knn_graph(raw_tg, top_k=args.iso_top_k).to(device)
        model.edge_dict = {("isolate", "knn", "isolate"): tg_knn, ("drug", "sim", "drug"): drug_sim}
        tg_inputs = (feats, partition_graphs(frames, ids, part, device), ann)
        t_nodes = torch.arange(len(ids), device=device)
        t_drugs = torch.full_like(t_nodes, labels.columns.get_loc(antibiotic))
        t_y = torch.tensor(truth, dtype=torch.float32, device=device)
        tr_i, va_i, te_i = tuple(np.flatnonzero(part == p) for p in range(3))
        counts2 = torch.bincount(t_y[tr_i].long(), minlength=2)
        w2 = len(tr_i) / (2.0 * counts2.clamp_min(1))
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt2 = torch.optim.Adam(trainable, lr=args.lr, weight_decay=args.weight_decay)

        best_loss, best_ep, best_state = float("inf"), 0, None
        h2 = History(out, model_name, fold, antibiotic, "stage2", layout="standard")
        for ep in range(1, args.epochs + 1):
            started_epoch = time.monotonic()
            model.train()
            model.core.drug_gine.eval()
            model.core.drug_proj.eval()
            opt2.zero_grad(set_to_none=True)
            lg = model(tg_inputs, t_nodes[tr_i], t_drugs[tr_i])
            loss = nn.functional.binary_cross_entropy_with_logits(lg, t_y[tr_i], weight=w2[t_y[tr_i].long()])
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
            opt2.step()
            model.eval()
            with torch.no_grad():
                vlg = model(tg_inputs, t_nodes[va_i], t_drugs[va_i])
                vloss = float(nn.functional.binary_cross_entropy_with_logits(vlg, t_y[va_i], weight=w2[t_y[va_i].long()]).item())
            if vloss < best_loss:
                best_loss, best_ep, best_state = vloss, ep, copy.deepcopy(model.state_dict())
            h2.record(ep, loss.detach(), val_loss=vloss, best_epoch=best_ep,
                      train_n=len(tr_i), lr=args.lr, epoch_seconds=time.monotonic() - started_epoch)
            if ep - best_ep >= args.patience:
                break
        h2.finish()

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            p_val = model(tg_inputs, t_nodes[va_i], t_drugs[va_i]).sigmoid().cpu().numpy()
            p_test = model(tg_inputs, t_nodes[te_i], t_drugs[te_i]).sigmoid().cpu().numpy()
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


if __name__ == "__main__":
    main()
