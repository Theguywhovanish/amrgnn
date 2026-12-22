"""Compute Section A (graph/zero-neighbour stats) and Section B (saved-prediction diagnostics)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_matched_five as base  # noqa: E402
import run_m4_joint_id as joint  # noqa: E402
from audit_joint_predictions import load_matched  # noqa: E402
from src.amr_hetero_sage import (  # noqa: E402
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    load_antibiotic_smiles,
)

OUT = ROOT / "experiments/joint_prediction_audit_v2/diagnostics_ab"


def section_a_graph_stats() -> dict:
    """Compute exact isolate/drug zero-edge fractions across training and evaluation."""
    labels = joint.shared_labels()
    ids = labels.index.tolist()
    all_drugs = labels.columns.tolist()
    smiles = load_antibiotic_smiles(all_drugs)
    drug_sim, _ = build_drug_similarity_graph(all_drugs, smiles, top_k=4)
    graph_frames = base.load_graphs()
    iso_knn = build_isolate_knn_graph([g.loc[ids, ids].to_numpy() for g in graph_frames], top_k=10)

    nodes, drugs = np.where(labels.notna().to_numpy())
    truth = labels.to_numpy()[nodes, drugs].astype(int)
    _, membership = joint.make_folds(labels, nodes, drugs, truth)

    n_iso = len(ids)
    n_drugs = len(all_drugs)

    # Static graphs
    iso_knn_deg = np.bincount(iso_knn[1].numpy(), minlength=n_iso)
    drug_sim_deg = np.bincount(drug_sim[1].numpy(), minlength=n_drugs)

    train_zero_res_all = []
    train_zero_res_mp_half = []
    val_zero_res = []
    test_zero_res = []
    train_drug_zero_res = []

    rng = np.random.default_rng(422)
    for fold in range(10):
        is_train = (membership != fold) & (membership != (fold + 1) % 10)
        is_val = membership == (fold + 1) % 10
        is_test = membership == fold

        tr_idx = np.flatnonzero(is_train[nodes])
        tr_pos = tr_idx[truth[tr_idx] == 1]

        # All training positive edges (used at validation/test)
        tr_iso_with_res = set(nodes[tr_pos].tolist())
        tr_drug_with_res = set(drugs[tr_pos].tolist())

        # Half-split during training step
        perm = rng.permutation(len(tr_idx))
        mp_half = tr_idx[perm[: len(tr_idx) // 2]]
        mp_pos = mp_half[truth[mp_half] == 1]
        mp_iso_with_res = set(nodes[mp_pos].tolist())

        tr_iso_set = np.flatnonzero(is_train)
        va_iso_set = np.flatnonzero(is_val)
        te_iso_set = np.flatnonzero(is_test)

        train_zero_res_all.append(float(np.mean([i not in tr_iso_with_res for i in tr_iso_set])))
        train_zero_res_mp_half.append(float(np.mean([i not in mp_iso_with_res for i in tr_iso_set])))
        val_zero_res.append(float(np.mean([i not in tr_iso_with_res for i in va_iso_set])))
        test_zero_res.append(float(np.mean([i not in tr_iso_with_res for i in te_iso_set])))
        train_drug_zero_res.append(float(np.mean([d not in tr_drug_with_res for d in range(n_drugs)])))

    return {
        "n_isolates": n_iso,
        "n_drugs": n_drugs,
        "n_pairs": len(nodes),
        "isolate_knn_edges": int(iso_knn.shape[1]),
        "isolate_knn_zero_edge_frac": float((iso_knn_deg == 0).mean()),
        "drug_sim_edges": int(drug_sim.shape[1]),
        "drug_sim_zero_edge_frac": float((drug_sim_deg == 0).mean()),
        "train_isolate_zero_res_full_train_graph_mean": float(np.mean(train_zero_res_all)),
        "train_isolate_zero_res_half_split_mean": float(np.mean(train_zero_res_mp_half)),
        "val_isolate_zero_res_mean": float(np.mean(val_zero_res)),
        "test_isolate_zero_res_mean": float(np.mean(test_zero_res)),
        "drug_zero_res_mean": float(np.mean(train_drug_zero_res)),
    }


def _oracle_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """Return (best_threshold, best_balanced_accuracy, mcc_at_best) on given (y, p)."""
    fpr, tpr, thresh = roc_curve(y, p, drop_intermediate=False)
    # Match > threshold rule by stepping down one float64 ulp
    cutoffs = np.nextafter(thresh.astype(np.float64), -np.inf)
    bacc = 0.5 * (tpr + (1.0 - fpr))
    best_i = int(np.argmax(bacc))
    c = float(cutoffs[best_i])
    pred = (p > c).astype(int)
    return c, float(bacc[best_i]), float(matthews_corrcoef(y, pred))


def section_b_saved_predictions() -> dict:
    """Compute items 7-11 from saved predictions only."""
    OUT.mkdir(parents=True, exist_ok=True)
    data, _, _ = load_matched(ROOT / "experiments")

    # 7. Per-drug AUROC and AUPRC + Drug-Prior Baseline (out-of-fold training resistance rate)
    drugs = sorted(data.drug.unique())
    drug_prior_preds = np.zeros(len(data), dtype=float)
    for fold in range(1, 11):
        tr_mask = (data.fold != fold) & (data.fold != (fold % 10) + 1)
        te_mask = data.fold == fold
        rates = data.loc[tr_mask].groupby("drug")["label"].mean().to_dict()
        drug_prior_preds[te_mask] = data.loc[te_mask, "drug"].map(rates).to_numpy()
    data["DrugPrior"] = drug_prior_preds

    per_drug_rows = []
    for drug in drugs:
        sub_d = data[data.drug == drug]
        row = {"drug": drug}
        for m in ("M4", "M5", "HeteroSAGE", "DrugPrior"):
            aucs, aps = [], []
            for fold in range(1, 11):
                sub_fd = sub_d[sub_d.fold == fold]
                aucs.append(roc_auc_score(sub_fd.label, sub_fd[m]))
                aps.append(average_precision_score(sub_fd.label, sub_fd[m]))
            row[f"{m}_auroc"] = float(np.mean(aucs))
            row[f"{m}_ap"] = float(np.mean(aps))
        per_drug_rows.append(row)
    per_drug_df = pd.DataFrame(per_drug_rows)
    per_drug_df.to_csv(OUT / "item7_per_drug_auroc_ap.csv", index=False)

    # Pooled DrugPrior AUROC/AP as well
    pooled_prior_auc = float(roc_auc_score(data.label, data.DrugPrior))
    pooled_prior_ap = float(average_precision_score(data.label, data.DrugPrior))

    # 8. Variance decomposition (R^2 of drug identity alone, isolate alone, additive drug+isolate)
    var_decomp = {}
    for m in ("M4", "M5", "HeteroSAGE"):
        y_score = data[m].to_numpy()
        total_var = float(np.var(y_score))
        drug_means = data.groupby("drug")[m].transform("mean").to_numpy()
        iso_means = data.groupby("id")[m].transform("mean").to_numpy()
        r2_drug = 1.0 - float(np.var(y_score - drug_means)) / total_var
        r2_iso = 1.0 - float(np.var(y_score - iso_means)) / total_var
        var_decomp[m] = {
            "total_var": total_var,
            "r2_drug_only": r2_drug,
            "r2_isolate_only": r2_iso,
        }

    # 9. Per-isolate spread across drugs + Spearman correlation between HeteroSAGE and M4
    iso_spread = {}
    for m in ("M4", "M5", "HeteroSAGE"):
        grp = data.groupby("id")[m]
        stds = grp.std().dropna()
        ranges = (grp.max() - grp.min()).dropna()
        iso_spread[m] = {
            "mean_within_isolate_std": float(stds.mean()),
            "median_within_isolate_std": float(stds.median()),
            "mean_within_isolate_range": float(ranges.mean()),
            "median_within_isolate_range": float(ranges.median()),
        }
    spearman_overall = float(spearmanr(data.HeteroSAGE, data.M4).statistic)
    spearman_by_fold = [
        float(spearmanr(sub.HeteroSAGE, sub.M4).statistic)
        for _, sub in data.groupby("fold")
    ]

    # 10. Stratified AUROC: (a) labeled drugs per isolate, (b) drug frequency, (c) isolate resistance burden
    iso_counts = data.groupby("id")["drug"].transform("count")
    iso_burden = data.groupby("id")["label"].transform("mean")
    drug_counts = data.groupby("drug")["id"].transform("count")

    data["iso_drug_count_bin"] = pd.qcut(iso_counts, q=3, duplicates="drop").astype(str)
    data["drug_freq_bin"] = pd.qcut(drug_counts, q=3, duplicates="drop").astype(str)
    data["iso_burden_bin"] = pd.cut(iso_burden, bins=[-0.01, 0.25, 0.75, 1.01], labels=["low(<=0.25)", "mid(0.25-0.75)", "high(>0.75)"]).astype(str)

    strat_rows = []
    for strat_col in ("iso_drug_count_bin", "drug_freq_bin", "iso_burden_bin"):
        for val, grp in data.groupby(strat_col):
            row = {"stratifier": strat_col, "bin": val, "n_pairs": len(grp), "pos_rate": float(grp.label.mean())}
            for m in ("M4", "M5", "HeteroSAGE"):
                row[f"{m}_auroc"] = float(roc_auc_score(grp.label, grp[m])) if grp.label.nunique() == 2 else np.nan
            strat_rows.append(row)
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(OUT / "item10_stratified_auroc.csv", index=False)

    # 11. Threshold analysis: (a) 0.5, (c) oracle per fold & pooled
    thresh_rows = []
    for fold, grp in data.groupby("fold"):
        y = grp.label.to_numpy()
        for m in ("M4", "M5", "HeteroSAGE"):
            p = grp[m].to_numpy()
            pred_05 = (p > 0.5).astype(int)
            bacc_05 = float(balanced_accuracy_score(y, pred_05))
            mcc_05 = float(matthews_corrcoef(y, pred_05))
            c_orc, bacc_orc, mcc_orc = _oracle_threshold(y, p)
            thresh_rows.append({
                "fold": int(fold),
                "model": m,
                "brier": float(brier_score_loss(y, p)),
                "bacc_0.5": bacc_05,
                "mcc_0.5": mcc_05,
                "oracle_thresh": c_orc,
                "bacc_oracle": bacc_orc,
                "mcc_oracle": mcc_orc,
            })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(OUT / "item11_thresholds_by_fold.csv", index=False)

    summary = {
        "item7_macro_averages": {
            m: {
                "macro_auroc": float(per_drug_df[f"{m}_auroc"].mean()),
                "macro_ap": float(per_drug_df[f"{m}_ap"].mean()),
            }
            for m in ("M4", "M5", "HeteroSAGE", "DrugPrior")
        },
        "item7_pooled_drug_prior": {"auroc": pooled_prior_auc, "ap": pooled_prior_ap},
        "item8_variance_decomposition": var_decomp,
        "item9_isolate_spread": iso_spread,
        "item9_spearman_hetero_vs_m4": {
            "pooled": spearman_overall,
            "fold_min": float(min(spearman_by_fold)),
            "fold_max": float(max(spearman_by_fold)),
            "fold_mean": float(np.mean(spearman_by_fold)),
        },
        "item11_threshold_summary": {
            m: {
                "mean_bacc_0.5": float(thresh_df[thresh_df.model == m]["bacc_0.5"].mean()),
                "mean_mcc_0.5": float(thresh_df[thresh_df.model == m]["mcc_0.5"].mean()),
                "mean_bacc_oracle": float(thresh_df[thresh_df.model == m]["bacc_oracle"].mean()),
                "mean_mcc_oracle": float(thresh_df[thresh_df.model == m]["mcc_oracle"].mean()),
                "fold9_bacc_0.5": float(thresh_df[(thresh_df.model == m) & (thresh_df.fold == 9)]["bacc_0.5"].iloc[0]),
                "fold9_mcc_0.5": float(thresh_df[(thresh_df.model == m) & (thresh_df.fold == 9)]["mcc_0.5"].iloc[0]),
                "fold9_oracle_thresh": float(thresh_df[(thresh_df.model == m) & (thresh_df.fold == 9)]["oracle_thresh"].iloc[0]),
                "fold9_bacc_oracle": float(thresh_df[(thresh_df.model == m) & (thresh_df.fold == 9)]["bacc_oracle"].iloc[0]),
                "fold9_mcc_oracle": float(thresh_df[(thresh_df.model == m) & (thresh_df.fold == 9)]["mcc_oracle"].iloc[0]),
            }
            for m in ("M4", "M5", "HeteroSAGE")
        },
    }
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sec_a = section_a_graph_stats()
    sec_b = section_b_saved_predictions()
    report = {"section_a": sec_a, "section_b": sec_b}
    (OUT / "summary_ab.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
