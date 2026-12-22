"""10-fold joint CV + LODO + LOCO benchmark for 20a, 20c, FiLM, CrossAttn, ECFP, and ID."""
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

import run_matched_five as base  # noqa: E402
import run_m4_joint_id as joint  # noqa: E402
from analyze_m4_paired_predictions import scores  # noqa: E402
from run_amr_drug_film import load_unitig_memmap  # noqa: E402
from src.amr_drug_cross_attn import AMRDrugCrossAttentionModel  # noqa: E402
from src.amr_drug_film import (  # noqa: E402
    ANTIBIOTIC_CLASSES,
    AMRDrugFiLMModel,
    IsolateBranch,
    build_drug_fingerprints,
    build_drug_graphs,
    load_antibiotic_smiles,
)
from src.amr_hetero_sage import build_drug_similarity_graph, build_isolate_knn_graph  # noqa: E402
from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph  # noqa: E402

OUT_DEFAULT = ROOT / "experiments/structure_benchmark"
M4_REF = ROOT / "experiments/m4_joint_id_10fold_rerun"
M5_REF = ROOT / "experiments/m5_joint_smiles_10fold_rerun"
METRICS = ("auroc", "pr_auc_ap", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me", "brier")


class NoRes20aModel(nn.Module):
    """20a baseline: IsolateBranch (128-d) + Drug encoder (128-d) -> Concat -> MLP."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        *,
        drug_encoder: str = "gine",
        drug_graphs=None,
        drug_fingerprints: torch.Tensor | None = None,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.drug_encoder_type = drug_encoder
        self.isolate_encoder = IsolateBranch(n_unitigs=n_unitigs, n_amr=n_amr, width=hidden_dim // 2)

        if drug_encoder == "gine":
            self.drug_gine = MolecularEncoder(hidden_dim=128, num_layers=3, dropout=0.1)
            self.drug_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, hidden_dim))
            xs, ei, ea, ag = [], [], [], []
            off = 0
            for d_idx, g in enumerate(drug_graphs):
                xs.append(g.x)
                ei.append(g.edge_index + off)
                ea.append(g.edge_attr)
                ag.append(torch.full((g.x.shape[0],), d_idx, dtype=torch.long))
                off += g.x.shape[0]
            self.register_buffer("drug_x", torch.cat(xs, 0))
            self.register_buffer("drug_ei", torch.cat(ei, 1))
            self.register_buffer("drug_ea", torch.cat(ea, 0))
            self.register_buffer("drug_ag", torch.cat(ag, 0))
        elif drug_encoder == "ecfp":
            self.register_buffer("drug_fps", drug_fingerprints.float())
            self.drug_proj = nn.Sequential(nn.LayerNorm(drug_fingerprints.shape[1]), nn.Linear(drug_fingerprints.shape[1], hidden_dim))
        elif drug_encoder == "id":
            self.drug_emb = nn.Embedding(n_drugs, hidden_dim)
        else:
            raise ValueError(drug_encoder)

        self.decoder = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_drugs(self, drug_indices: torch.Tensor, use_id: bool = True) -> torch.Tensor:
        if self.drug_encoder_type == "id":
            if not use_id:
                return torch.zeros((len(drug_indices), self.drug_emb.embedding_dim), device=drug_indices.device)
            return self.drug_emb(drug_indices)
        if self.drug_encoder_type == "ecfp":
            return self.drug_proj(self.drug_fps)[drug_indices]
        # GINE: encode only unique requested drugs so held-out drugs never enter BatchNorm1d
        unique_d, inv = torch.unique(drug_indices, sorted=True, return_inverse=True)
        atom_mask = (self.drug_ag.unsqueeze(1) == unique_d.unsqueeze(0)).any(dim=1)
        kept = atom_mask.nonzero(as_tuple=True)[0]
        remap_n = torch.full((self.drug_x.shape[0],), -1, dtype=torch.long, device=drug_indices.device)
        remap_n[kept] = torch.arange(len(kept), device=drug_indices.device)
        remap_g = torch.full((int(self.drug_ag.max().item()) + 1,), -1, dtype=torch.long, device=drug_indices.device)
        remap_g[unique_d] = torch.arange(len(unique_d), device=drug_indices.device)
        e_mask = atom_mask[self.drug_ei[0]] & atom_mask[self.drug_ei[1]]
        batch = MolecularGraph(
            x=self.drug_x[kept],
            edge_index=remap_n[self.drug_ei[:, e_mask]],
            edge_attr=self.drug_ea[e_mask],
            batch=remap_g[self.drug_ag[kept]],
        )
        return self.drug_proj(self.drug_gine(batch))[inv]

    def forward(self, inputs, nodes, drug_indices, use_id: bool = True):
        u, g, a = inputs
        iso_h = self.isolate_encoder(u, g, a)[nodes]
        drug_h = self._encode_drugs(drug_indices, use_id=use_id)
        return self.decoder(torch.cat([iso_h, drug_h], dim=-1)).flatten()


class NoRes20cModel(nn.Module):
    """20c baseline: 2-layer HeteroGraphSAGE on isolate_knn + drug_sim only (no res edges) + skip concat."""

    def __init__(self, n_unitigs: int, n_amr: int, n_drugs: int, drug_graphs, iso_knn: torch.Tensor, drug_sim: torch.Tensor, drug_sim_w: torch.Tensor, hidden_dim: int = 128):
        super().__init__()
        from diagnose_hetero_sage_cd import AblationHeteroSAGE

        self.core = AblationHeteroSAGE(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=drug_graphs,
            num_layers=2,
            skip_concat=True,
            hidden_dim=hidden_dim,
        )
        self.edge_dict = {
            ("isolate", "knn", "isolate"): iso_knn,
            ("drug", "sim", "drug"): drug_sim,
        }
        self.weight_dict = {("drug", "sim", "drug"): drug_sim_w}

    def forward(self, inputs, nodes, drug_indices, use_id: bool = True):
        return self.core(inputs, self.edge_dict, nodes, drug_indices, self.weight_dict)


def _tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresh = roc_curve(y, p, drop_intermediate=False)
    cutoffs = np.nextafter(thresh.astype(np.float64), -np.inf)
    bacc = 0.5 * (tpr + (1.0 - fpr))
    return float(cutoffs[int(np.argmax(bacc))])


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def _macro_auroc(y: np.ndarray, d: np.ndarray, p: np.ndarray) -> float:
    vals = []
    for di in np.unique(d):
        m = d == di
        if len(np.unique(y[m])) == 2:
            vals.append(roc_auc_score(y[m], p[m]))
    return float(np.mean(vals))


def fit_model(
    model: nn.Module,
    inputs: tuple,
    nodes: torch.Tensor,
    drugs: torch.Tensor,
    truth: torch.Tensor,
    partitions: tuple,
    n_drugs: int,
    *,
    use_id_train: bool = True,
    use_id_eval: bool = True,
    max_epochs: int = 100,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int | None = None,
    history=None,
):
    train, valid, test = partitions
    train_t = torch.as_tensor(train, dtype=torch.long, device=truth.device)
    counts = torch.bincount(2 * drugs[train_t] + truth[train_t].long(), minlength=2 * n_drugs)
    weights = len(train_t) / ((counts > 0).sum() * counts.clamp_min(1))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _forward(idx, use_id):
        if isinstance(model, AMRDrugCrossAttentionModel):
            return model(inputs, nodes[idx], drugs[idx])
        return model(inputs, nodes[idx], drugs[idx], use_id=use_id)

    best_auc = -1.0
    best_epoch = 0
    state = None
    y_val_np = truth[valid].cpu().numpy()
    d_val_np = drugs[valid].cpu().numpy()

    for epoch in range(1, max_epochs + 1):
        model.train()
        if not batch_size or len(train_t) <= batch_size:
            opt.zero_grad(set_to_none=True)
            logits = _forward(train_t, use_id_train)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, truth[train_t], weight=weights[2 * drugs[train_t] + truth[train_t].long()]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            train_loss, updates = loss.detach(), 1
        else:
            train_loss, updates = 0.0, 0
            perm = torch.randperm(len(train_t), device=truth.device)
            for s in range(0, len(train_t), batch_size):
                b_idx = train_t[perm[s : s + batch_size]]
                opt.zero_grad(set_to_none=True)
                logits = _forward(b_idx, use_id_train)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, truth[b_idx], weight=weights[2 * drugs[b_idx] + truth[b_idx].long()]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                if history is not None:
                    train_loss += loss.detach() * (len(b_idx) / len(train_t))
                    updates += 1

        model.eval()
        with torch.no_grad():
            if not batch_size or len(valid) <= batch_size:
                p_val = _forward(valid, use_id_eval).sigmoid().cpu().numpy()
            else:
                v_t = torch.as_tensor(valid, dtype=torch.long, device=truth.device)
                p_val = torch.cat([
                    _forward(v_t[s : s + batch_size], use_id_eval).sigmoid()
                    for s in range(0, len(v_t), batch_size)
                ]).cpu().numpy()
        val_auc = _macro_auroc(y_val_np, d_val_np, p_val)
        if val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch
            state = copy.deepcopy(model.state_dict())
        if history is not None:
            history.record(epoch, train_loss, updates=updates, y=y_val_np, probability=p_val,
                           macro_auroc=val_auc, best_epoch=best_epoch)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        if not batch_size or len(valid) <= batch_size:
            p_val = _forward(valid, use_id_eval).sigmoid().cpu().numpy()
            p_test = _forward(test, use_id_eval).sigmoid().cpu().numpy()
        else:
            v_t = torch.as_tensor(valid, dtype=torch.long, device=truth.device)
            te_t = torch.as_tensor(test, dtype=torch.long, device=truth.device)
            p_val = torch.cat([_forward(v_t[s : s + batch_size], use_id_eval).sigmoid() for s in range(0, len(v_t), batch_size)]).cpu().numpy()
            p_test = torch.cat([_forward(te_t[s : s + batch_size], use_id_eval).sigmoid() for s in range(0, len(te_t), batch_size)]).cpu().numpy()
    return p_test, p_val, best_epoch


def load_context(device: torch.device):
    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    smiles = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles)
    drug_fps = build_drug_fingerprints(all_drugs, smiles).to(device)
    drug_sim, drug_sim_w = build_drug_similarity_graph(all_drugs, smiles, top_k=4)
    drug_sim, drug_sim_w = drug_sim.to(device), drug_sim_w.to(device)

    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    seed, membership = joint.make_folds(labels, nodes, drugs, truth)

    graph_frames = base.load_graphs()
    graphs = [base.normalized_adjacency(g.loc[ids, ids].to_numpy()).to(device) for g in graph_frames]
    iso_knn = build_isolate_knn_graph([g.loc[ids, ids].to_numpy() for g in graph_frames], top_k=10).to(device)

    calls = base.read_calls()
    packed, lookup = load_unitig_memmap()
    cols = np.array([lookup[ident] for ident in ids])
    candidates = np.sort(np.random.default_rng(422).choice(len(packed), 16384, replace=False))
    bits = (packed[candidates[:, None], cols // 8] >> (cols % 8)) & 1

    return {
        "labels": labels,
        "ids": ids,
        "all_drugs": all_drugs,
        "drug_graphs": drug_graphs,
        "drug_fps": drug_fps,
        "drug_sim": drug_sim,
        "drug_sim_w": drug_sim_w,
        "iso_knn": iso_knn,
        "graphs": graphs,
        "calls": calls,
        "bits": bits,
        "nodes": nodes,
        "drugs": drugs,
        "truth": truth,
        "membership": membership,
        "seed": seed,
    }


def make_model(name: str, n_unitigs: int, n_amr: int, ctx: dict, device: torch.device) -> tuple[nn.Module, int | None]:
    n_drugs = len(ctx["all_drugs"])
    if name == "20a_GINE":
        return NoRes20aModel(n_unitigs, n_amr, n_drugs, drug_encoder="gine", drug_graphs=ctx["drug_graphs"]).to(device), None
    if name == "20a_ECFP":
        return NoRes20aModel(n_unitigs, n_amr, n_drugs, drug_encoder="ecfp", drug_fingerprints=ctx["drug_fps"]).to(device), None
    if name == "20a_ID":
        return NoRes20aModel(n_unitigs, n_amr, n_drugs, drug_encoder="id").to(device), None
    if name == "20c_GINE_Skip":
        return NoRes20cModel(n_unitigs, n_amr, n_drugs, ctx["drug_graphs"], ctx["iso_knn"], ctx["drug_sim"], ctx["drug_sim_w"]).to(device), None
    if name == "20a_FiLM_GINE":
        return AMRDrugFiLMModel(n_unitigs, n_amr, n_drugs, drug_graphs=ctx["drug_graphs"], id_dropout=1.0).to(device), None
    if name == "20a_FiLM_ECFP":
        return AMRDrugFiLMModel(n_unitigs, n_amr, n_drugs, drug_encoder="fingerprint", drug_fingerprints=ctx["drug_fps"], id_dropout=1.0).to(device), None
    if name == "20a_CrossAttn":
        return AMRDrugCrossAttentionModel(n_unitigs, n_amr, n_drugs, drug_graphs=ctx["drug_graphs"]).to(device), 8192
    raise ValueError(f"Unknown model {name}")


def run_joint_10fold(ctx, device: torch.device, out_dir: Path, models: tuple[str, ...]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = ctx["labels"]
    ids, all_drugs = ctx["ids"], ctx["all_drugs"]
    nodes, drugs, truth = ctx["nodes"], ctx["drugs"], ctx["truth"]
    membership = ctx["membership"]

    ref_splits = pd.read_csv(M4_REF / "splits.csv", dtype={"id": str})
    splits = pd.DataFrame({"id": ids, "test_fold": membership + 1})
    pd.testing.assert_frame_equal(splits, ref_splits)
    splits.to_csv(out_dir / "splits.csv", index=False)

    tn, td, ty = (torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32)))
    pred_dfs = {m: [] for m in models}
    summary_rows = []

    for fold in range(10):
        is_train = (membership != fold) & (membership != (fold + 1) % 10)
        partitions = tuple(
            np.flatnonzero(mask[nodes])
            for mask in (is_train, membership == (fold + 1) % 10, membership == fold)
        )
        freq = ctx["bits"][:, is_train].mean(axis=1)
        rank = np.argsort(-freq * (1 - freq), kind="stable")
        selected = rank[freq[rank] * (1 - freq[rank]) > 0][:862]
        vocabulary = base.fit_vocabulary(ctx["calls"], labels.index[is_train].tolist())
        inputs = (
            torch.tensor(ctx["bits"][selected].T.copy(), dtype=torch.float32, device=device),
            ctx["graphs"],
            torch.from_numpy(base.encode(ctx["calls"], ids, vocabulary)).to(device),
        )
        va, te = partitions[1], partitions[2]
        m4_ref_df = pd.read_csv(M4_REF / f"fold_{fold + 1:02d}_M4_predictions.csv", dtype={"id": str})

        for m_name in models:
            torch.manual_seed(422 + fold)
            torch.cuda.manual_seed_all(422 + fold)
            model, bsz = make_model(m_name, len(selected), len(vocabulary), ctx, device)
            p_test, p_val, best_ep = fit_model(
                model, inputs, tn, td, ty, partitions, len(all_drugs), batch_size=bsz,
                history=base.History(out_dir, m_name, fold + 1, stage="joint"),
            )
            t_val = _tune_threshold(truth[va], p_val)

            df_fold = pd.DataFrame({
                "fold": fold + 1,
                "id": labels.index[nodes[te]],
                "drug": labels.columns[drugs[te]],
                "label": truth[te],
                "probability": p_test,
                "val_thresh": t_val,
                "best_epoch": best_ep,
            })
            pd.testing.assert_frame_equal(df_fold[["id", "drug", "label"]], m4_ref_df[["id", "drug", "label"]])
            pred_dfs[m_name].append(df_fold)
            pair_dir = out_dir / "joint_predictions" / m_name
            pair_dir.mkdir(parents=True, exist_ok=True)
            df_fold.to_csv(pair_dir / f"fold_{fold + 1:02d}.csv", index=False)

            # Macro over 18 drugs in this fold
            bacc_05, bacc_vt, mcc_vt, aurocs, aps, briers = [], [], [], [], [], []
            for di in range(len(all_drugs)):
                m = drugs[te] == di
                yt, pt = truth[te][m], p_test[m]
                aurocs.append(roc_auc_score(yt, pt))
                aps.append(average_precision_score(yt, pt))
                briers.append(brier_score_loss(yt, pt))
                bacc_05.append(balanced_accuracy_score(yt, (pt > 0.5).astype(int)))
                bacc_vt.append(balanced_accuracy_score(yt, (pt > t_val).astype(int)))
                mcc_vt.append(matthews_corrcoef(yt, (pt > t_val).astype(int)))
            summary_rows.append({
                "model": m_name,
                "fold": fold + 1,
                "best_epoch": best_ep,
                "val_thresh": t_val,
                "auroc": float(np.mean(aurocs)),
                "pr_auc_ap": float(np.mean(aps)),
                "brier": float(np.mean(briers)),
                "ece": _ece(truth[te], p_test),
                "bacc_0.5": float(np.mean(bacc_05)),
                "bacc_val_thresh": float(np.mean(bacc_vt)),
                "mcc_val_thresh": float(np.mean(mcc_vt)),
            })
        print(f"[Joint 10-fold] completed fold {fold + 1}/10", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "joint_fold_summary.csv", index=False)
    fields = ["auroc", "pr_auc_ap", "brier", "ece", "bacc_0.5", "bacc_val_thresh", "mcc_val_thresh", "best_epoch"]
    display = base.save_named_summary(summary_df.groupby("model")[fields].mean(), out_dir,
                                      stage="joint", filename="joint_model_summary.csv")
    print(display.round(4).to_string(index=False), flush=True)

    # Paired isolate-cluster Bayesian bootstrap vs M4 & M5
    m4_all = pd.concat([
        pd.read_csv(M4_REF / f"fold_{f:02d}_M4_predictions.csv", dtype={"id": str}).assign(fold=f)
        for f in range(1, 11)
    ], ignore_index=True).set_index(["fold", "drug", "id"]).sort_index()
    m5_all = pd.concat([
        pd.read_csv(M5_REF / f"fold_{f:02d}_M5_predictions.csv", dtype={"id": str}).assign(fold=f)
        for f in range(1, 11)
    ], ignore_index=True).set_index(["fold", "drug", "id"]).sort_index()

    if not m4_all.index.is_unique or not m5_all.index.is_unique:
        raise ValueError("Duplicate reference prediction keys")
    pd.testing.assert_series_equal(m4_all["label"], m5_all["label"])
    matched = m4_all[["label"]].copy()
    matched["M4"] = m4_all["probability"]
    matched["M5"] = m5_all["probability"]
    for m_name in models:
        df_m = pd.concat(pred_dfs[m_name], ignore_index=True).set_index(["fold", "drug", "id"]).sort_index()
        matched[m_name] = df_m["probability"]
    matched = matched.reset_index()

    rng = np.random.default_rng(422)
    draws = 2000
    all_names = ["M4", "M5", *models]
    total = {n: np.zeros((draws + 1, len(METRICS))) for n in all_names}
    for fold, grp in matched.groupby("fold"):
        ids_f = pd.Index(grp.id.unique())
        w = rng.exponential(size=(draws + 1, len(ids_f)))
        w[0] = 1.0
        for name in all_names:
            f_arr = np.zeros_like(total[name])
            for _, dg in grp.groupby("drug"):
                f_arr += scores(dg.label.to_numpy(), dg[name].to_numpy(), w[:, ids_f.get_indexer(dg.id)], metrics=METRICS) / len(all_drugs)
            total[name] += f_arr / 10.0

    paired_rows = []
    for m_name in models:
        for base_name in ("M4", "M5"):
            diff = total[m_name] - total[base_name]
            lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
            for idx, metric in enumerate(METRICS):
                paired_rows.append({
                    "comparison": f"{m_name} - {base_name}",
                    "metric": metric,
                    "mean_diff": float(diff[0, idx]),
                    "ci_lower_95": float(lo[idx]),
                    "ci_upper_95": float(hi[idx]),
                })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "joint_paired_vs_m4_m5.csv", index=False)


def run_cold_eval(ctx, device: torch.device, out_dir: Path, mode: str, models: tuple[str, ...]) -> None:
    """Run Leave-One-Drug-Out (lodo) or Leave-One-Class-Out (loco) with use_id=False at test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = ctx["labels"]
    ids, all_drugs = ctx["ids"], ctx["all_drugs"]
    nodes, drugs, truth = ctx["nodes"], ctx["drugs"], ctx["truth"]
    membership = ctx["membership"]
    tn, td, ty = (torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32)))

    if mode == "lodo":
        tasks = [(d_name, {di}) for di, d_name in enumerate(all_drugs)]
    else:
        classes = sorted({ANTIBIOTIC_CLASSES[d] for d in all_drugs})
        tasks = [(cls, {di for di, d in enumerate(all_drugs) if ANTIBIOTIC_CLASSES[d] == cls}) for cls in classes]

    rows = []
    is_train_iso = membership != 0
    for t_idx, (task_name, held_drugs) in enumerate(tasks):
        held_mask = np.isin(drugs, list(held_drugs))
        tr_idx = np.flatnonzero(is_train_iso[nodes] & (~held_mask))
        va_idx = np.flatnonzero((~is_train_iso[nodes]) & (~held_mask))
        te_idx = np.flatnonzero(held_mask)
        partitions = (tr_idx, va_idx, te_idx)

        freq = ctx["bits"][:, is_train_iso].mean(axis=1)
        rank = np.argsort(-freq * (1 - freq), kind="stable")
        selected = rank[freq[rank] * (1 - freq[rank]) > 0][:862]
        vocabulary = base.fit_vocabulary(ctx["calls"], labels.index[is_train_iso].tolist())
        inputs = (
            torch.tensor(ctx["bits"][selected].T.copy(), dtype=torch.float32, device=device),
            ctx["graphs"],
            torch.from_numpy(base.encode(ctx["calls"], ids, vocabulary)).to(device),
        )

        for m_name in models:
            torch.manual_seed(422 + t_idx)
            torch.cuda.manual_seed_all(422 + t_idx)
            model, bsz = make_model(m_name, len(selected), len(vocabulary), ctx, device)
            p_test, p_val, best_ep = fit_model(
                model, inputs, tn, td, ty, partitions, len(all_drugs),
                use_id_train=True, use_id_eval=False, batch_size=bsz,
                history=base.History(out_dir, m_name, t_idx + 1, stage=mode),
            )
            t_val = _tune_threshold(truth[va_idx], p_val)
            for di in sorted(held_drugs):
                dm = drugs[te_idx] == di
                yt, pt = truth[te_idx][dm], p_test[dm]
                rows.append({
                    "mode": mode,
                    "held_out_group": task_name,
                    "antibiotic": all_drugs[di],
                    "model": m_name,
                    "best_epoch": best_ep,
                    "auroc": float(roc_auc_score(yt, pt)),
                    "pr_auc_ap": float(average_precision_score(yt, pt)),
                    "brier": float(brier_score_loss(yt, pt)),
                    "bacc_0.5": float(balanced_accuracy_score(yt, (pt > 0.5).astype(int))),
                    "bacc_val_thresh": float(balanced_accuracy_score(yt, (pt > t_val).astype(int))),
                    "mcc_val_thresh": float(matthews_corrcoef(yt, (pt > t_val).astype(int))),
                })
        print(f"[{mode.upper()}] completed {t_idx + 1}/{len(tasks)} ({task_name})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{mode}_per_drug.csv", index=False)
    summary = df.groupby("model")[["auroc", "pr_auc_ap", "brier", "bacc_0.5", "bacc_val_thresh", "mcc_val_thresh", "best_epoch"]].mean()
    summary.to_csv(out_dir / f"{mode}_summary.csv")
    print(f"\n=== {mode.upper()} Summary (equal weight per drug) ===", flush=True)
    display = base.save_named_summary(summary, out_dir, stage=mode, filename=f"{mode}_model_summary.csv")
    print(display.round(4).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--skip-joint", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = load_context(device)
    started = time.monotonic()

    if not args.skip_joint:
        joint_models = ("20a_GINE", "20c_GINE_Skip", "20a_FiLM_GINE", "20a_CrossAttn")
        run_joint_10fold(ctx, device, args.out, joint_models)

    if not args.skip_cold:
        cold_models = ("20a_ID", "20a_ECFP", "20a_GINE", "20a_FiLM_GINE", "20a_FiLM_ECFP", "20a_CrossAttn")
        run_cold_eval(ctx, device, args.out, "lodo", cold_models)
        run_cold_eval(ctx, device, args.out, "loco", cold_models)

    print(f"Benchmark completed in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
