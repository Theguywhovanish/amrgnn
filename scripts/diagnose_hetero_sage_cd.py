"""Run Section C (fresh-checkpoint & raw-feature probes) and Section D (2-fold x 3-seed ablations)."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score, roc_curve
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_matched_five as base  # noqa: E402
import run_m4_joint_id as joint  # noqa: E402
from run_amr_drug_film import load_unitig_memmap  # noqa: E402
from run_amr_hetero_sage import _bipartite_edges  # noqa: E402
from src.amr_hetero_sage import (  # noqa: E402
    AMRHeteroSAGEModel,
    EDGE_TYPES,
    build_drug_graphs,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    load_antibiotic_smiles,
)

OUT = ROOT / "experiments/joint_prediction_audit_v2/diagnostics_cd"


def prepare_data(device: torch.device):
    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    smiles = load_antibiotic_smiles(all_drugs)
    drug_graphs = build_drug_graphs(all_drugs, smiles)
    drug_sim, drug_sim_weight = build_drug_similarity_graph(all_drugs, smiles, top_k=4)
    drug_sim = drug_sim.to(device)
    drug_sim_weight = drug_sim_weight.to(device)

    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    _, membership = joint.make_folds(labels, nodes, drugs, truth)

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
        "drug_sim": drug_sim,
        "drug_sim_weight": drug_sim_weight,
        "iso_knn": iso_knn,
        "graphs": graphs,
        "calls": calls,
        "bits": bits,
        "nodes": nodes,
        "drugs": drugs,
        "truth": truth,
        "membership": membership,
    }


def fold_inputs(ctx, fold: int, device: torch.device):
    labels = ctx["labels"]
    ids = ctx["ids"]
    bits = ctx["bits"]
    nodes, drugs, truth = ctx["nodes"], ctx["drugs"], ctx["truth"]
    membership = ctx["membership"]

    is_train = (membership != fold) & (membership != (fold + 1) % 10)
    partitions = tuple(
        np.flatnonzero(mask[nodes])
        for mask in (is_train, membership == (fold + 1) % 10, membership == fold)
    )
    freq = bits[:, is_train].mean(axis=1)
    rank = np.argsort(-freq * (1 - freq), kind="stable")
    selected = rank[freq[rank] * (1 - freq[rank]) > 0][:862]
    vocabulary = base.fit_vocabulary(ctx["calls"], labels.index[is_train].tolist())
    inputs = (
        torch.tensor(bits[selected].T.copy(), dtype=torch.float32, device=device),
        ctx["graphs"],
        torch.from_numpy(base.encode(ctx["calls"], ids, vocabulary)).to(device),
    )
    tn, td, ty = (torch.as_tensor(x, device=device) for x in (nodes, drugs, truth.astype(np.float32)))
    return inputs, tn, td, ty, partitions, len(selected), len(vocabulary)


def _mean_pairwise_cosine(x: torch.Tensor) -> float:
    x_norm = nn.functional.normalize(x, dim=-1)
    cos = x_norm @ x_norm.t()
    n = cos.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=cos.device)
    return float(cos[mask].mean().item())


def _tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresh = roc_curve(y, p, drop_intermediate=False)
    cutoffs = np.nextafter(thresh.astype(np.float64), -np.inf)
    bacc = 0.5 * (tpr + (1.0 - fpr))
    return float(cutoffs[int(np.argmax(bacc))])


def run_section_c_diagnostics(ctx, device: torch.device) -> dict:
    """Items 12-17 on a fresh Fold 1 run (since no .pt checkpoints were saved in experiments/amr_hetero_sage)."""
    inputs, tn, td, ty, partitions, n_unitigs, n_amr = fold_inputs(ctx, fold=0, device=device)
    n_drugs = len(ctx["all_drugs"])
    train, valid, test = partitions
    train_t = torch.as_tensor(train, dtype=torch.long, device=device)
    counts = torch.bincount(2 * td[train_t] + ty[train_t].long(), minlength=2 * n_drugs)
    weights = len(train_t) / ((counts > 0).sum() * counts.clamp_min(1))

    def make_edges(mp_idx: torch.Tensor, include_res: bool = True):
        if include_res:
            i2d, d2i = _bipartite_edges(tn[mp_idx], td[mp_idx], ty[mp_idx])
        else:
            i2d = torch.empty((2, 0), dtype=torch.long, device=device)
            d2i = torch.empty((2, 0), dtype=torch.long, device=device)
        return {
            ("isolate", "knn", "isolate"): ctx["iso_knn"],
            ("drug", "sim", "drug"): ctx["drug_sim"],
            ("isolate", "res", "drug"): i2d,
            ("drug", "rev_res", "isolate"): d2i,
        }, {("drug", "sim", "drug"): ctx["drug_sim_weight"]}

    # Item 16a: Linear/MLP probe on raw features (unitigs + AMR + drug one-hot)
    x_raw = torch.cat([inputs[0], inputs[2]], dim=1).cpu().numpy()
    d_onehot = np.eye(n_drugs, dtype=np.float32)
    X_tr = np.concatenate([x_raw[tn[train].cpu().numpy()], d_onehot[td[train].cpu().numpy()]], axis=1)
    X_te = np.concatenate([x_raw[tn[test].cpu().numpy()], d_onehot[td[test].cpu().numpy()]], axis=1)
    clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")
    clf.fit(X_tr, ty[train].cpu().numpy())
    raw_probe_auroc = float(roc_auc_score(ty[test].cpu().numpy(), clf.predict_proba(X_te)[:, 1]))

    # Train fresh Fold 1 baseline HeteroSAGE and log curves (Item 17)
    torch.manual_seed(422)
    torch.cuda.manual_seed_all(422)
    model = AMRHeteroSAGEModel(n_unitigs, n_amr, n_drugs, ctx["drug_graphs"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    eval_edges_with_res, eval_w = make_edges(train_t, include_res=True)
    eval_edges_no_res, _ = make_edges(train_t, include_res=False)

    train_keys = tn[train_t] * n_drugs + td[train_t]
    unique_keys, inverse = torch.unique(train_keys, sorted=True, return_inverse=True)

    curves = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, 26):
        model.train()
        perm = torch.randperm(len(unique_keys), device=device)
        mid = len(unique_keys) // 2
        p_first = torch.zeros(len(unique_keys), dtype=torch.bool, device=device)
        p_first[perm[:mid]] = True
        m_first = p_first[inverse]
        ep_losses = []
        for mp_idx, sup_idx in ((train_t[m_first], train_t[~m_first]), (train_t[~m_first], train_t[m_first])):
            tr_edges, tr_w = make_edges(mp_idx, include_res=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, tr_edges, tn[sup_idx], td[sup_idx], tr_w)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, ty[sup_idx], weight=weights[2 * td[sup_idx] + ty[sup_idx].long()]
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_logits_res = model(inputs, eval_edges_with_res, tn[valid], td[valid], eval_w)
            val_loss = float(nn.functional.binary_cross_entropy_with_logits(
                val_logits_res, ty[valid], weight=weights[2 * td[valid] + ty[valid].long()]
            ).item())
            val_auroc_test_style = float(roc_auc_score(ty[valid].cpu().numpy(), val_logits_res.sigmoid().cpu().numpy()))

            # Validation AUROC with training-style edges (other-drug edges on val isolates present)
            val_tr_edges, _ = make_edges(torch.cat([train_t, torch.as_tensor(valid, device=device)[:len(valid)//2]]), include_res=True)
            val_logits_tr = model(inputs, val_tr_edges, tn[valid], td[valid], eval_w)
            val_auroc_train_style = float(roc_auc_score(ty[valid].cpu().numpy(), val_logits_tr.sigmoid().cpu().numpy()))

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        curves.append({
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)),
            "val_loss": val_loss,
            "val_auroc_test_style": val_auroc_test_style,
            "val_auroc_train_style": val_auroc_tr if False else val_auroc_train_style,
        })

    model.load_state_dict(best_state)
    model.eval()

    # Item 12: Shortcut test on validation isolates (with vs without their other-drug phenotype edges)
    val_t = torch.as_tensor(valid, dtype=torch.long, device=device)
    perm_v = torch.randperm(len(val_t), device=device)
    v_mp = val_t[perm_v[: len(val_t) // 2]]
    v_sup = val_t[perm_v[len(val_t) // 2 :]]
    edges_with_val, _ = make_edges(torch.cat([train_t, v_mp]), include_res=True)
    with torch.no_grad():
        p_with = model.predict_proba(inputs, edges_with_val, tn[v_sup], td[v_sup], eval_w).cpu().numpy()
        p_without = model.predict_proba(inputs, eval_edges_with_res, tn[v_sup], td[v_sup], eval_w).cpu().numpy()
    shortcut_with = float(roc_auc_score(ty[v_sup].cpu().numpy(), p_with))
    shortcut_without = float(roc_auc_score(ty[v_sup].cpu().numpy(), p_without))

    # Item 14 & 15: Layer activations, neighbour norms, and pairwise cosine similarity (oversmoothing)
    with torch.no_grad():
        x0_iso = model.isolate_encoder(*inputs)
        x0_drug = model.encode_all_drugs()
        h0 = {"isolate": x0_iso, "drug": x0_drug}
        h1_raw = model.hetero_sage.layers[0](h0, eval_edges_with_res, eval_w)
        h1 = {k: torch.relu(v) for k, v in h1_raw.items()}
        h2_raw = model.hetero_sage.layers[1](h1, eval_edges_with_res, eval_w)
        h2 = {k: torch.relu(v) for k, v in h2_raw.items()}

        tr_iso_ids = torch.unique(tn[train_t])
        te_iso_ids = torch.unique(tn[test])

        # Item 16b: Linear probe on layer-2 embeddings
        e2_tr = torch.cat([h2["isolate"][tn[train]], h2["drug"][td[train]]], dim=1).cpu().numpy()
        e2_te = torch.cat([h2["isolate"][tn[test]], h2["drug"][td[test]]], dim=1).cpu().numpy()
        clf2 = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")
        clf2.fit(e2_tr, ty[train].cpu().numpy())
        emb_probe_auroc = float(roc_auc_score(ty[test].cpu().numpy(), clf2.predict_proba(e2_te)[:, 1]))

    return {
        "note": "Fresh Fold 1 run (best_epoch=" + str(best_epoch) + ") since experiments/amr_hetero_sage contains no saved .pt checkpoints.",
        "item12_shortcut_test": {
            "val_auroc_with_other_drug_edges": shortcut_with,
            "val_auroc_without_other_drug_edges": shortcut_without,
        },
        "item14_activations_train_vs_test_isolates": {
            "layer0_train_mean_std": [float(h0["isolate"][tr_iso_ids].mean()), float(h0["isolate"][tr_iso_ids].std())],
            "layer0_test_mean_std": [float(h0["isolate"][te_iso_ids].mean()), float(h0["isolate"][te_iso_ids].std())],
            "layer1_train_mean_std": [float(h1["isolate"][tr_iso_ids].mean()), float(h1["isolate"][tr_iso_ids].std())],
            "layer1_test_mean_std": [float(h1["isolate"][te_iso_ids].mean()), float(h1["isolate"][te_iso_ids].std())],
            "layer2_train_mean_std": [float(h2["isolate"][tr_iso_ids].mean()), float(h2["isolate"][tr_iso_ids].std())],
            "layer2_test_mean_std": [float(h2["isolate"][te_iso_ids].mean()), float(h2["isolate"][te_iso_ids].std())],
            "drug_layer0_mean_std": [float(h0["drug"].mean()), float(h0["drug"].std())],
            "drug_layer2_mean_std": [float(h2["drug"].mean()), float(h2["drug"].std())],
        },
        "item15_oversmoothing_pairwise_cosine": {
            "isolate_input": _mean_pairwise_cosine(h0["isolate"]),
            "isolate_layer1": _mean_pairwise_cosine(h1["isolate"]),
            "isolate_layer2": _mean_pairwise_cosine(h2["isolate"]),
            "drug_input": _mean_pairwise_cosine(h0["drug"]),
            "drug_layer1": _mean_pairwise_cosine(h1["drug"]),
            "drug_layer2": _mean_pairwise_cosine(h2["drug"]),
        },
        "item16_linear_probes": {
            "raw_features_probe_auroc": raw_probe_auroc,
            "layer2_embeddings_probe_auroc": emb_probe_auroc,
        },
        "item17_training_curves_first_10_epochs": curves[:10],
    }


class AblationHeteroSAGE(nn.Module):
    """Flexible ablation wrapper for Section D (depth, skip, aggregator, normalization, edge masking)."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        drug_graphs,
        *,
        num_layers: int = 2,
        skip_concat: bool = False,
        aggregator: str = "mean",
        use_layernorm: bool = True,
        use_self_path: bool = True,
        hidden_dim: int = 128,
    ):
        super().__init__()
        from src.amr_drug_film import IsolateBranch
        from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph

        self.num_layers = num_layers
        self.skip_concat = skip_concat
        self.aggregator = aggregator
        self.use_layernorm = use_layernorm
        self.use_self_path = use_self_path
        self.hidden_dim = hidden_dim

        self.isolate_encoder = IsolateBranch(n_unitigs=n_unitigs, n_amr=n_amr, width=hidden_dim // 2)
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

        self.self_lins = nn.ModuleList([
            nn.ModuleDict({"isolate": nn.Linear(hidden_dim, hidden_dim), "drug": nn.Linear(hidden_dim, hidden_dim)})
            for _ in range(num_layers)
        ])
        self.rel_lins = nn.ModuleList([
            nn.ModuleDict({"__".join(et): nn.Linear(hidden_dim, hidden_dim, bias=False) for et in EDGE_TYPES})
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.ModuleDict({"isolate": nn.LayerNorm(hidden_dim), "drug": nn.LayerNorm(hidden_dim)})
            for _ in range(num_layers)
        ])
        self.drop = nn.Dropout(0.2)

        dec_in = (4 * hidden_dim) if (skip_concat and num_layers > 0) else (2 * hidden_dim)
        self.decoder = nn.Sequential(
            nn.LayerNorm(dec_in),
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, 1),
        )

    def _agg(self, x_src: torch.Tensor, edge_index: torch.Tensor, num_dst: int, weight: torch.Tensor | None) -> torch.Tensor:
        out = x_src.new_zeros((num_dst, x_src.shape[1]))
        if edge_index.numel() == 0:
            return out
        src, dst = edge_index[0], edge_index[1]
        msg = x_src[src]
        if weight is not None:
            w = weight.to(msg.dtype).unsqueeze(1)
            out.index_add_(0, dst, msg * w)
            if self.aggregator == "mean":
                denom = x_src.new_zeros((num_dst, 1))
                denom.index_add_(0, dst, w)
                out = out / denom.clamp_min(1.0)
        else:
            out.index_add_(0, dst, msg)
            if self.aggregator == "mean":
                denom = torch.bincount(dst, minlength=num_dst).to(msg.dtype).unsqueeze(1)
                out = out / denom.clamp_min(1.0)
        return out

    def forward(self, inputs, edge_dict, nodes, drugs, weight_dict):
        from src.chemistry.molecular_encoder import MolecularGraph

        u, g, a = inputs
        h0_iso = self.isolate_encoder(u, g, a)
        batch = MolecularGraph(x=self.drug_x, edge_index=self.drug_ei, edge_attr=self.drug_ea, batch=self.drug_ag)
        h0_drug = self.drug_proj(self.drug_gine(batch))
        h = {"isolate": h0_iso, "drug": h0_drug}

        for li in range(self.num_layers):
            out = {
                k: (self.self_lins[li][k](v) if self.use_self_path else v.new_zeros(v.shape))
                for k, v in h.items()
            }
            for et in EDGE_TYPES:
                if et not in edge_dict:
                    continue
                s_t, _, d_t = et
                agg = self._agg(h[s_t], edge_dict[et], h[d_t].shape[0], weight_dict.get(et))
                out[d_t] = out[d_t] + self.rel_lins[li]["__".join(et)](agg)
            if self.use_layernorm:
                out = {k: self.norms[li][k](v) for k, v in out.items()}
            if li < self.num_layers - 1:
                h = {k: self.drop(torch.relu(v)) for k, v in out.items()}
            else:
                h = {k: torch.relu(v) for k, v in out.items()}

        if self.skip_concat and self.num_layers > 0:
            pair = torch.cat([h0_iso[nodes], h0_drug[drugs], h["isolate"][nodes], h["drug"][drugs]], dim=-1)
        else:
            pair = torch.cat([h["isolate"][nodes], h["drug"][drugs]], dim=-1)
        return self.decoder(pair).flatten()


def run_ablation_config(
    ctx,
    device: torch.device,
    name: str,
    *,
    p_mask: float = 0.5,
    no_bipartite: bool = False,
    num_layers: int = 2,
    skip_concat: bool = False,
    aggregator: str = "mean",
    use_layernorm: bool = True,
    use_self_path: bool = True,
    lr: float = 1e-3,
    select_by: str = "loss",
    max_epochs: int = 60,
    patience: int = 15,
) -> dict:
    """Run 2 folds (folds 1 and 9) x 3 seeds (422, 423, 424) for one ablation."""
    folds = (0, 8)  # 0-indexed -> Fold 1 and Fold 9 (the collapsed fold)
    seeds = (422, 423, 424)
    n_drugs = len(ctx["all_drugs"])
    rows = []

    for fold in folds:
        inputs, tn, td, ty, partitions, n_unitigs, n_amr = fold_inputs(ctx, fold, device)
        train, valid, test = partitions
        train_t = torch.as_tensor(train, dtype=torch.long, device=device)
        counts = torch.bincount(2 * td[train_t] + ty[train_t].long(), minlength=2 * n_drugs)
        weights = len(train_t) / ((counts > 0).sum() * counts.clamp_min(1))

        def build_edges(mp_idx: torch.Tensor):
            if no_bipartite or mp_idx.numel() == 0:
                i2d = torch.empty((2, 0), dtype=torch.long, device=device)
                d2i = torch.empty((2, 0), dtype=torch.long, device=device)
            else:
                i2d, d2i = _bipartite_edges(tn[mp_idx], td[mp_idx], ty[mp_idx])
            return {
                ("isolate", "knn", "isolate"): ctx["iso_knn"],
                ("drug", "sim", "drug"): ctx["drug_sim"],
                ("isolate", "res", "drug"): i2d,
                ("drug", "rev_res", "isolate"): d2i,
            }, {("drug", "sim", "drug"): ctx["drug_sim_weight"]}

        eval_edges, eval_w = build_edges(torch.empty(0, dtype=torch.long, device=device) if (no_bipartite or p_mask == 1.0) else train_t)
        train_keys = tn[train_t] * n_drugs + td[train_t]
        unique_keys, inverse = torch.unique(train_keys, sorted=True, return_inverse=True)

        for seed in seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = AblationHeteroSAGE(
                n_unitigs,
                n_amr,
                n_drugs,
                ctx["drug_graphs"],
                num_layers=num_layers,
                skip_concat=skip_concat,
                aggregator=aggregator,
                use_layernorm=use_layernorm,
                use_self_path=use_self_path,
            ).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

            best_metric = float("inf") if select_by == "loss" else -float("inf")
            best_epoch = 0
            best_state = None
            for epoch in range(1, max_epochs + 1):
                model.train()
                if p_mask == 1.0 or no_bipartite:
                    tr_edges, tr_w = build_edges(torch.empty(0, dtype=torch.long, device=device))
                    opt.zero_grad(set_to_none=True)
                    logits = model(inputs, tr_edges, tn[train_t], td[train_t], tr_w)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, ty[train_t], weight=weights[2 * td[train_t] + ty[train_t].long()]
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                else:
                    perm = torch.randperm(len(unique_keys), device=device)
                    mid = int(len(unique_keys) * (1.0 - p_mask))
                    p_mp = torch.zeros(len(unique_keys), dtype=torch.bool, device=device)
                    p_mp[perm[:mid]] = True
                    m_mp = p_mp[inverse]
                    for mp_idx, sup_idx in ((train_t[m_mp], train_t[~m_mp]), (train_t[~m_mp], train_t[m_mp])):
                        if sup_idx.numel() == 0:
                            continue
                        tr_edges, tr_w = build_edges(mp_idx)
                        opt.zero_grad(set_to_none=True)
                        logits = model(inputs, tr_edges, tn[sup_idx], td[sup_idx], tr_w)
                        loss = nn.functional.binary_cross_entropy_with_logits(
                            logits, ty[sup_idx], weight=weights[2 * td[sup_idx] + ty[sup_idx].long()]
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        opt.step()

                model.eval()
                with torch.no_grad():
                    v_logits = model(inputs, eval_edges, tn[valid], td[valid], eval_w)
                    v_loss = float(nn.functional.binary_cross_entropy_with_logits(
                        v_logits, ty[valid], weight=weights[2 * td[valid] + ty[valid].long()]
                    ).item())
                    v_auc = float(roc_auc_score(ty[valid].cpu().numpy(), v_logits.sigmoid().cpu().numpy()))
                score_sel = v_loss if select_by == "loss" else v_auc
                improved = (score_sel < best_metric) if select_by == "loss" else (score_sel > best_metric)
                if improved:
                    best_metric = score_sel
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                if epoch - best_epoch >= patience:
                    break

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p_val = model(inputs, eval_edges, tn[valid], td[valid], eval_w).sigmoid().cpu().numpy()
                p_test = model(inputs, eval_edges, tn[test], td[test], eval_w).sigmoid().cpu().numpy()
            y_val = ty[valid].cpu().numpy()
            y_test = ty[test].cpu().numpy()
            t_val = _tune_threshold(y_val, p_val)

            # Macro-averaged over the 18 drugs in this fold
            d_test = td[test].cpu().numpy()
            aucs = [roc_auc_score(y_test[d_test == di], p_test[d_test == di]) for di in range(n_drugs)]
            rows.append({
                "ablation": name,
                "fold": fold + 1,
                "seed": seed,
                "best_epoch": best_epoch,
                "macro_auroc": float(np.mean(aucs)),
                "pooled_auroc": float(roc_auc_score(y_test, p_test)),
                "bacc_0.5": float(balanced_accuracy_score(y_test, (p_test > 0.5).astype(int))),
                "bacc_val_thresh": float(balanced_accuracy_score(y_test, (p_test > t_val).astype(int))),
                "mcc_val_thresh": float(matthews_corrcoef(y_test, (p_test > t_val).astype(int))),
                "within_iso_std": float(pd.Series(p_test).groupby(tn[test].cpu().numpy()).std().mean()),
            })

    df = pd.DataFrame(rows)
    return {
        "ablation": name,
        "macro_auroc_mean": float(df.macro_auroc.mean()),
        "macro_auroc_std": float(df.macro_auroc.std()),
        "pooled_auroc_mean": float(df.pooled_auroc.mean()),
        "bacc_0.5_mean": float(df["bacc_0.5"].mean()),
        "bacc_val_thresh_mean": float(df.bacc_val_thresh.mean()),
        "mcc_val_thresh_mean": float(df.mcc_val_thresh.mean()),
        "within_iso_std_mean": float(df.within_iso_std.mean()),
        "best_epoch_mean": float(df.best_epoch.mean()),
        "rows": rows,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = prepare_data(device)
    started = time.monotonic()

    sec_c = run_section_c_diagnostics(ctx, device)
    (OUT / "section_c.json").write_text(json.dumps(sec_c, indent=2), encoding="utf-8")
    print("Completed Section C", flush=True)

    ablations = [
        ("18a_baseline_pmask_0.5", dict(p_mask=0.5)),
        ("18b_pmask_1.0_all_masked", dict(p_mask=1.0)),
        ("19_no_bipartite_edges", dict(no_bipartite=True)),
        ("20a_0_layers_mlp_only", dict(num_layers=0)),
        ("20b_1_layer", dict(num_layers=1)),
        ("20c_2_layers_skip_concat", dict(num_layers=2, skip_concat=True)),
        ("21a_sum_aggregator", dict(aggregator="sum")),
        ("21b_no_layernorm", dict(use_layernorm=False)),
        ("21c_no_self_path", dict(use_self_path=False)),
        ("22a_lr_3e-4_val_auroc_sel", dict(lr=3e-4, select_by="auroc")),
        ("22b_lr_1e-4_val_auroc_sel", dict(lr=1e-4, select_by="auroc")),
        ("22c_pmask1_skip_lr3e-4_auroc", dict(p_mask=1.0, skip_concat=True, lr=3e-4, select_by="auroc")),
    ]
    results = []
    all_rows = []
    for name, kw in ablations:
        res = run_ablation_config(ctx, device, name, **kw)
        all_rows.extend(res.pop("rows"))
        results.append(res)
        print(
            f"{name:32s} macro_auroc={res['macro_auroc_mean']:.4f} "
            f"bacc_val={res['bacc_val_thresh_mean']:.4f} "
            f"iso_std={res['within_iso_std_mean']:.4f} ep={res['best_epoch_mean']:.1f}",
            flush=True,
        )

    pd.DataFrame(results).to_csv(OUT / "section_d_summary.csv", index=False)
    pd.DataFrame(all_rows).to_csv(OUT / "section_d_folds.csv", index=False)
    print(f"All C & D diagnostics complete in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
