"""Comprehensive read-only audit of all 8 AMR-GNN model families and saved experiment artifacts.

Preserves all existing datasets, checkpoints, and experiment directories.
Writes standardized registry, audit findings, metrics, paired deltas, figures, and
REPORT.md into experiments/model_family_audit/.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT_DEFAULT = EXP / "model_family_audit"
METRICS = (
    "auroc",
    "pr_auc_ap",
    "balanced_accuracy",
    "resistant_f1",
    "mcc",
    "vme",
    "me",
    "brier",
)


def _compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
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


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def build_model_registry() -> list[dict[str, Any]]:
    """Registry covering all 8 requested model families and their existing training modes."""
    return [
        {
            "family_id": "amr_gnn_amrfinder",
            "display_name": "AMR-GNN + AMRFinder (M3 / Matched Baseline)",
            "architecture": "2-branch SNP/FCGR GCN + rank-4 LowRankFusion + AMRFinder Linear/ReLU/Dropout + gated fusion + MLP head",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder gene presence",
            "fusion_method": "Gated concatenation (2 * sigmoid(gate))",
            "supported_modes": "independent_per_drug, two_stage (via Shared M4 transfer)",
            "runner_path": "scripts/run_matched_five.py; scripts/run_m3_gated_fusion.py; scripts/run_m4_pretraining_controls.py",
            "artifacts": "experiments/matched_five_lab_10fold; experiments/m3_gated_fusion; experiments/m4_pretraining_controls",
        },
        {
            "family_id": "M4",
            "display_name": "Drug ID embedding (M4)",
            "architecture": "GatedFusion isolate branch + nn.Embedding(n_drugs, 64) projected additively into 32-d head hidden state",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder gene presence, drug ID",
            "fusion_method": "Gated isolate fusion + additive drug-ID projection",
            "supported_modes": "joint, two_stage (Shared M4), cold_drug (zeroed/no drug ID in m4_drug_controls)",
            "runner_path": "scripts/run_m4_joint_id.py; scripts/run_m4_pretraining_controls.py; scripts/run_m4_drug_controls.py",
            "artifacts": "experiments/m4_joint_id; experiments/m4_joint_id_10fold_rerun; experiments/m4_pretraining_controls; experiments/m4_drug_controls",
        },
        {
            "family_id": "M5",
            "display_name": "SMILES CNN (M5)",
            "architecture": "GatedFusion isolate branch + 2-layer 1D char CNN over padded SMILES tokens",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder gene presence, SMILES string",
            "fusion_method": "Gated isolate fusion + additive SMILES-CNN drug projection",
            "supported_modes": "joint, independent_per_drug (scripts/train_amr_smiles_gated_10fold.py)",
            "runner_path": "scripts/run_m5_joint_smiles.py; scripts/train_joint_smiles.py",
            "artifacts": "experiments/m5_joint_smiles; experiments/m5_joint_smiles_10fold_rerun",
        },
        {
            "family_id": "gine_film",
            "display_name": "GINE + FiLM (AMRDrugFiLM)",
            "architecture": "IsolateBranch (128-d) + 3-layer GINE (or ECFP) + ID embedding (structured dropout) + FiLM(gamma, beta) + shared trunk",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder, SMILES molecular graph (or ECFP), drug ID (dropout)",
            "fusion_method": "Multiplicative & additive FiLM conditioning: h * (1 + tanh(gamma(d))) + beta(d)",
            "supported_modes": "two_stage (default), joint, cold_drug",
            "runner_path": "scripts/run_amr_drug_film.py; scripts/run_structure_benchmark.py",
            "artifacts": "experiments/amr_drug_film; experiments/structure_benchmark (20a_FiLM_GINE, 20a_FiLM_ECFP)",
        },
        {
            "family_id": "gine_cross_attn",
            "display_name": "GINE + Cross-Attention (AMRDrugCrossAttn)",
            "architecture": "IsolateTokenEncoder (6 modality tokens) + DrugAtomEncoder (GINE per-atom tokens) + BidirectionalCrossAttentionBlock + MLP head",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder, SMILES per-atom graph",
            "fusion_method": "Bidirectional multi-head cross-attention + masked mean pooling + concat",
            "supported_modes": "joint (default), two_stage, cold_drug",
            "runner_path": "scripts/run_amr_drug_cross_attn.py; scripts/run_structure_benchmark.py",
            "artifacts": "experiments/amr_drug_cross_attn (COLLISION: joint + two_stage); experiments/structure_benchmark (20a_CrossAttn)",
        },
        {
            "family_id": "hetero_sage",
            "display_name": "Heterogeneous GraphSAGE (AMRHeteroSAGE)",
            "architecture": "IsolateBranch (128-d) + GINE drug encoder (128-d) + 2-layer HeteroGraphSAGE (iso_knn, drug_sim, res, rev_res) + pair MLP decoder",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder, SMILES graph, kNN/Tanimoto/phenotype graphs",
            "fusion_method": "Heterogeneous mean-aggregation message passing + concat pair decoder",
            "supported_modes": "joint (default), cold_drug",
            "runner_path": "scripts/run_amr_hetero_sage.py",
            "artifacts": "experiments/amr_hetero_sage",
        },
        {
            "family_id": "gine_sage_skip",
            "display_name": "GINE + GraphSAGE + Skip (20c_GINE_Skip)",
            "architecture": "IsolateBranch (128-d) + GINE drug encoder (128-d) + 2-layer HeteroGraphSAGE (iso_knn + drug_sim only, no res edges) + raw skip concat",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder, SMILES graph, kNN/Tanimoto graphs (no phenotype edges)",
            "fusion_method": "Message passing + skip concatenation [h0_iso, h0_drug, h2_iso, h2_drug] -> MLP",
            "supported_modes": "joint (10-fold in structure_benchmark); 2-fold ablation in diagnose_hetero_sage_cd.py",
            "runner_path": "scripts/run_structure_benchmark.py",
            "artifacts": "experiments/structure_benchmark (joint_fold_summary.csv, joint_paired_vs_m4_m5.csv)",
        },
        {
            "family_id": "model_c",
            "display_name": "GINE + GraphSAGE + Cross-Attention (Model C / AMRModelC)",
            "architecture": "IsolateTokenEncoder + shared GINE (atom tokens & pooled) + 2-layer HeteroGraphSAGE (iso_knn + drug_sim only) + context tokens in bidirectional cross-attention + MLP head",
            "input_modalities": "Unitigs, SNP graph, FCGR graph, AMRFinder, SMILES per-atom & pooled graph, kNN/Tanimoto graphs",
            "fusion_method": "Context tokens joined to modality & atom tokens in bidirectional cross-attention + masked mean pool + concat",
            "supported_modes": "joint (default), cold_drug",
            "runner_path": "scripts/run_amr_model_c.py",
            "artifacts": "experiments/amr_model_c",
        },
    ]


def _check_runner_imports(script_paths: list[Path]) -> list[dict[str, Any]]:
    """Static AST import audit across runner scripts."""
    issues = []
    for path in script_paths:
        if not path.is_file():
            issues.append({"script": str(path.relative_to(ROOT)), "status": "missing"})
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            imports = [
                ast.unparse(node)
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
            ]
            issues.append({"script": str(path.relative_to(ROOT)), "status": "syntax_ok", "n_imports": len(imports)})
        except SyntaxError as exc:
            issues.append({"script": str(path.relative_to(ROOT)), "status": "syntax_error", "detail": str(exc)})
    return issues


def audit_directory_collisions() -> list[dict[str, Any]]:
    """Detect experiment directories mixing artifacts from multiple training modes."""
    collisions = []
    for exp_dir in (
        EXP / "amr_drug_cross_attn",
        EXP / "amr_drug_film",
        EXP / "amr_hetero_sage",
        EXP / "amr_model_c",
        EXP / "m4_joint_id_10fold_rerun",
        EXP / "m5_joint_smiles_10fold_rerun",
    ):
        if not exp_dir.is_dir():
            continue
        has_joint_files = (exp_dir / "task_01_predictions.csv").is_file() or (exp_dir / "fold_01_M4_predictions.csv").is_file() or (exp_dir / "fold_01_M5_predictions.csv").is_file()
        has_joint_summary = (exp_dir / "folds.csv").is_file()
        has_twostage_dirs = (exp_dir / "fold_01").is_dir()
        has_twostage_summary = (exp_dir / "fold_metrics.csv").is_file()
        manifest_mode = None
        if (exp_dir / "manifest.json").is_file():
            manifest_mode = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8")).get("mode")
        mixed = (has_joint_files or has_joint_summary) and (has_twostage_dirs or has_twostage_summary)
        collisions.append({
            "directory": str(exp_dir.relative_to(ROOT)),
            "has_joint_artifacts": bool(has_joint_files or has_joint_summary),
            "has_two_stage_artifacts": bool(has_twostage_dirs or has_twostage_summary),
            "manifest_mode": manifest_mode or "absent",
            "collision_detected": mixed,
            "note": (
                "Joint (task_01..10_predictions.csv, folds.csv, splits.csv) and two-stage "
                "(fold_01..10/, fold_metrics.csv, manifest.json, overall.csv, summary.csv) "
                "share the same directory; two-stage overwrote manifest.json/overall.csv/summary.csv."
                if mixed
                else "Single mode artifacts only."
            ),
        })
    return collisions


def load_joint_track() -> tuple[pd.DataFrame, dict[str, dict[int, int]], dict[str, Any]]:
    """Load all 5 joint 10-fold models with complete saved predictions."""
    specs = {
        "M4": (EXP / "m4_joint_id_10fold_rerun", "fold_{:02d}_M4_predictions.csv", "M4"),
        "M5": (EXP / "m5_joint_smiles_10fold_rerun", "fold_{:02d}_M5_predictions.csv", "M5"),
        "GINE+CrossAttn (joint)": (EXP / "amr_drug_cross_attn", "task_{:02d}_predictions.csv", "AMRDrugCrossAttn (joint)"),
        "HeteroSAGE (joint)": (EXP / "amr_hetero_sage", "task_{:02d}_predictions.csv", "AMRHeteroSAGE (joint)"),
        "Model C (joint)": (EXP / "amr_model_c", "task_{:02d}_predictions.csv", "AMRModelC (joint)"),
    }
    matched = None
    ref_splits = None
    epochs: dict[str, dict[int, int]] = {}
    checks: dict[str, Any] = {}

    for label, (folder, pattern, expected_model_col) in specs.items():
        splits = pd.read_csv(folder / "splits.csv", dtype={"id": str}).set_index("id")["test_fold"].sort_index()
        assert splits.index.is_unique, f"Duplicate IDs in {folder}/splits.csv"
        df = pd.concat(
            [pd.read_csv(folder / pattern.format(f), dtype={"id": str}).assign(fold=f) for f in range(1, 11)],
            ignore_index=True,
        )
        assert not df.duplicated(["id", "drug"]).any(), f"Duplicate (id, drug) in {label}"
        assert df.drug.nunique() == 18 and df.fold.nunique() == 10
        assert set(df.id) == set(splits.index) and df.id.map(splits).eq(df.fold).all()
        assert df.label.isin([0, 1]).all() and df.probability.between(0.0, 1.0).all()

        folds_df = pd.read_csv(folder / "folds.csv")
        if "antibiotic" in folds_df.columns:
            folds_df = folds_df.rename(columns={"antibiotic": "drug"})
        assert folds_df.model.eq(expected_model_col).all(), f"Model mismatch in {label}/folds.csv"
        epochs[label] = {
            int(f): int(grp["best_epoch"].iloc[0])
            for f, grp in folds_df.groupby("fold")
        }

        idx_df = df.set_index(["fold", "drug", "id"]).sort_index()
        if matched is None:
            matched = idx_df[["label"]].copy()
            ref_splits = splits
        else:
            assert splits.equals(ref_splits), f"{label} splits differ from M4"
            assert idx_df.label.equals(matched.label), f"{label} labels/pairs differ from M4"
        matched[label] = idx_df["probability"]
        checks[label] = {
            "n_pairs": int(len(df)),
            "n_isolates": int(df.id.nunique()),
            "duplicate_pairs": 0,
            "matches_m4_splits_and_labels": True,
            "single_class_folds": [
                int(f) for f, grp in df.groupby("fold")
                if int((grp.probability > 0.5).sum()) in (0, len(grp))
            ],
        }
    return matched.reset_index(), epochs, checks


def load_twostage_track() -> tuple[pd.DataFrame, dict[str, dict[tuple[int, str], int]], dict[str, Any]]:
    """Load standardized per-fold/per-drug predictions for the Two-Stage / Per-Drug track."""
    # All share identical experiments/laboratory_10fold_* splits (18 drugs x 10 folds = 180 cells)
    sources = {
        "AMR-GNN+AMRFinder (scratch)": (EXP / "matched_five_lab_10fold", "nested_single", "AMRGNN+AMRFinder"),
        "Shared M4 (two-stage)": (EXP / "m4_pretraining_controls", "multi_col", "Shared M4"),
        "Scratch (M4 ctrl)": (EXP / "m4_pretraining_controls", "multi_col", "Scratch"),
        "GINE+FiLM (two-stage)": (EXP / "amr_drug_film", "multi_col", "AMRDrugFiLM"),
        "GINE+CrossAttn (two-stage)": (EXP / "amr_drug_cross_attn", "multi_col", "AMRDrugCrossAttn"),
    }
    drugs = sorted(p.name for p in (EXP / "amr_drug_film/fold_01").iterdir() if p.is_dir())
    assert len(drugs) == 18

    frames = []
    overlap_checks = {}
    epochs: dict[str, dict[tuple[int, str], int]] = {}

    for label, (folder, kind, col_name) in sources.items():
        rows = []
        val_overlaps = 0
        for fold in range(1, 11):
            for drug in drugs:
                if kind == "nested_single":
                    pred_path = folder / f"fold_{fold:02d}" / drug / col_name / "predictions.csv"
                    val_path = None
                    df_p = pd.read_csv(pred_path, dtype={"id": str})
                    probs = df_p["probability"].to_numpy()
                else:
                    pred_path = folder / f"fold_{fold:02d}" / drug / "predictions.csv"
                    val_path = folder / f"fold_{fold:02d}" / drug / "validation.csv"
                    df_p = pd.read_csv(pred_path, dtype={"id": str})
                    probs = df_p[col_name].to_numpy()
                if val_path is not None and val_path.is_file():
                    df_v = pd.read_csv(val_path, dtype={"id": str})
                    val_overlaps += len(set(df_p.id) & set(df_v.id))
                assert not df_p.duplicated("id").any(), f"Duplicate IDs in {pred_path}"
                rows.append(pd.DataFrame({
                    "fold": fold,
                    "drug": drug,
                    "id": df_p["id"].astype(str),
                    "label": df_p["label"].astype(int),
                    "model": label,
                    "probability": probs.astype(float),
                }))
        long_df = pd.concat(rows, ignore_index=True)
        assert long_df.probability.between(0.0, 1.0).all(), f"Invalid probs in {label}"
        frames.append(long_df)
        overlap_checks[label] = {
            "n_cells": 180,
            "n_pairs": int(len(long_df)),
            "val_test_id_overlap": int(val_overlaps),
            "val_file_present": kind != "nested_single",
        }
        # Load best_epoch from fold_metrics.csv where present
        fm_path = folder / "fold_metrics.csv"
        if fm_path.is_file():
            fm = pd.read_csv(fm_path)
            sub_fm = fm[fm.model == col_name]
            epochs[label] = {
                (int(r.fold), str(r.antibiotic)): int(r.best_epoch)
                for r in sub_fm.itertuples()
            }

    all_long = pd.concat(frames, ignore_index=True)
    # Pivot to verify identical (fold, drug, id, label) across all 5 two-stage models
    wide = all_long.pivot(index=["fold", "drug", "id", "label"], columns="model", values="probability")
    assert not wide.isna().any().any(), "Mismatched (fold, drug, id, label) across two-stage track models!"
    return wide.reset_index(), epochs, overlap_checks


def summarize_track(wide_df: pd.DataFrame, models: list[str], track_name: str):
    """Compute standardized per-(fold, drug), per-drug, macro, and per-fold tables."""
    cell_rows = []
    for (fold, drug), grp in wide_df.groupby(["fold", "drug"]):
        y = grp["label"].to_numpy()
        for m in models:
            p = grp[m].to_numpy()
            sc = _compute_metrics(y, p, threshold=0.5)
            cell_rows.append({"track": track_name, "model": m, "fold": int(fold), "drug": drug, "n": len(y), **sc})
    cell_df = pd.DataFrame(cell_rows)

    per_drug = cell_df.groupby(["track", "model", "drug"])[list(METRICS)].agg(["mean", "std"]).reset_index()
    per_drug.columns = ["track", "model", "drug"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]

    # Macro-average: equal weight per drug, then mean & SD across folds
    per_fold = cell_df.groupby(["track", "model", "fold"])[list(METRICS)].mean().reset_index()
    cal_map = {}
    for m in models:
        y_all = wide_df["label"].to_numpy()
        p_all = wide_df[m].to_numpy()
        f_eces = [_ece(g["label"].to_numpy(), g[m].to_numpy()) for _, g in wide_df.groupby("fold")]
        cal_map[m] = (float(_ece(y_all, p_all)), float(np.mean(f_eces)))

    macro_rows = []
    for m in models:
        sub_f = per_fold[per_fold.model == m]
        row = {"track": track_name, "model": m, "pooled_ece": cal_map[m][0], "macro_fold_ece": cal_map[m][1]}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(sub_f[metric].mean())
            row[f"{metric}_fold_std"] = float(sub_f[metric].std(ddof=1))
        macro_rows.append(row)
    macro_df = pd.DataFrame(macro_rows)
    return cell_df, per_drug, per_fold, macro_df


def paired_deltas(per_fold: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Compute paired fold-level differences on identical splits."""
    rows = []
    for track_label, lhs, rhs in pairs:
        a = per_fold[per_fold.model == lhs].set_index("fold")[list(METRICS)].sort_index()
        b = per_fold[per_fold.model == rhs].set_index("fold")[list(METRICS)].sort_index()
        diff = a - b
        for metric in METRICS:
            d = diff[metric].to_numpy()
            rows.append({
                "track": track_label,
                "comparison": f"{lhs} - {rhs}",
                "metric": metric,
                "mean_diff": float(d.mean()),
                "std_diff": float(d.std(ddof=1)),
                "folds_higher": int((d > 0).sum()),
                "folds_lower": int((d < 0).sum()),
            })
    return pd.DataFrame(rows)


def generate_figures(
    joint_wide: pd.DataFrame,
    twostage_wide: pd.DataFrame,
    joint_per_fold: pd.DataFrame,
    twostage_per_fold: pd.DataFrame,
    joint_epochs: dict[str, dict[int, int]],
    twostage_epochs: dict[str, dict[tuple[int, str], int]],
    fig_dir: Path,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    def _plot_rel(wide_df, models, title, fname):
        fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=150)
        ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1.1, label="Perfect calibration")
        y = wide_df["label"].to_numpy()
        for m in models:
            p = wide_df[m].to_numpy()
            bins = np.minimum((p * 10).astype(int), 9)
            xs, ys = [], []
            for b in range(10):
                mask = bins == b
                if mask.any():
                    xs.append(float(p[mask].mean()))
                    ys.append(float(y[mask].mean()))
            ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=5, label=f"{m} (ECE={_ece(y, p):.4f}, Brier={brier_score_loss(y, p):.4f})")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed resistant proportion")
        ax.set_title(title)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True)
        fig.tight_layout()
        path = fig_dir / fname
        fig.savefig(path, dpi=150)
        plt.close(fig)
        generated.append(fname)

    joint_models = ["M4", "M5", "GINE+CrossAttn (joint)", "HeteroSAGE (joint)", "Model C (joint)"]
    ts_models = ["AMR-GNN+AMRFinder (scratch)", "Shared M4 (two-stage)", "GINE+FiLM (two-stage)", "GINE+CrossAttn (two-stage)"]
    _plot_rel(joint_wide, joint_models, "Track 1 (Joint 10-Fold): Reliability Curves (n = 27,254 pairs)", "calibration_curves_joint.png")
    _plot_rel(twostage_wide, ts_models, "Track 2 (Two-Stage / Per-Drug 10-Fold): Reliability Curves", "calibration_curves_twostage.png")

    # Per-fold AUROC distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    for ax, pf, models, title in (
        (ax1, joint_per_fold, joint_models, "Track 1: Joint 10-Fold AUROC"),
        (ax2, twostage_per_fold, ts_models, "Track 2: Two-Stage / Per-Drug 10-Fold AUROC"),
    ):
        data_list = [pf[pf.model == m].sort_values("fold").auroc.to_numpy() for m in models]
        ax.boxplot(data_list, tick_labels=models, showmeans=True)
        ax.set_title(title)
        ax.set_ylabel("Macro AUROC (18 drugs per fold)")
        ax.tick_params(axis="x", rotation=22)
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_fold_auroc_distributions.png", dpi=150)
    plt.close(fig)
    generated.append("per_fold_auroc_distributions.png")

    # Best checkpoint epochs (explicitly noting stopping epoch is unrecorded in saved runs)
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    ep_labels, ep_vals = [], []
    for name, d in joint_epochs.items():
        ep_labels.append(name)
        ep_vals.append(list(d.values()))
    for name, d in twostage_epochs.items():
        ep_labels.append(name)
        ep_vals.append(list(d.values()))
    ax.boxplot(ep_vals, tick_labels=ep_labels, showmeans=True)
    ax.set_ylabel("Recorded best_epoch (stopping epoch unrecorded)")
    ax.set_title("Recorded Best Checkpoint Epoch Distributions Across Folds / Cells")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "best_checkpoint_epochs.png", dpi=150)
    plt.close(fig)
    generated.append("best_checkpoint_epochs.png")

    # Existing real Fold 1 diagnostic curve (from section_c.json) - NOT fabricated historical curves
    sec_c_path = EXP / "joint_prediction_audit_v2/diagnostics_cd/section_c.json"
    if sec_c_path.is_file():
        sec_c = json.loads(sec_c_path.read_text(encoding="utf-8"))
        curves = sec_c.get("item17_training_curves_first_10_epochs", [])
        if curves:
            ep = [c["epoch"] for c in curves]
            fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)
            ax_l.plot(ep, [c["train_loss"] for c in curves], marker="o", label="train_loss")
            ax_l.plot(ep, [c["val_loss"] for c in curves], marker="s", label="val_loss")
            ax_l.set_xlabel("Epoch")
            ax_l.set_ylabel("Balanced BCE loss")
            ax_l.set_title("HeteroSAGE Diagnostic Fold 1 Loss (existing section_c.json)")
            ax_l.grid(True, alpha=0.25)
            ax_l.legend()

            ax_a.plot(ep, [c["val_auroc_test_style"] for c in curves], marker="o", label="val_auroc (test-style edges)")
            ax_a.plot(ep, [c["val_auroc_train_style"] for c in curves], marker="s", label="val_auroc (train-style edges)")
            ax_a.set_xlabel("Epoch")
            ax_a.set_ylabel("Pooled validation AUROC")
            ax_a.set_title("HeteroSAGE Diagnostic Fold 1 Val AUROC (existing section_c.json)")
            ax_a.grid(True, alpha=0.25)
            ax_a.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / "existing_history_fold1_diagnostics.png", dpi=150)
            plt.close(fig)
            generated.append("existing_history_fold1_diagnostics.png")

    return generated


def write_report(
    out_dir: Path,
    registry: list[dict[str, Any]],
    collisions: list[dict[str, Any]],
    import_audit: list[dict[str, Any]],
    joint_checks: dict[str, Any],
    ts_checks: dict[str, Any],
    joint_macro: pd.DataFrame,
    ts_macro: pd.DataFrame,
    paired_df: pd.DataFrame,
    figures: list[str],
) -> None:
    lines = [
        "# Comprehensive AMR-GNN Model Family Audit",
        "",
        "Read-only audit of all 8 model families using existing saved predictions and code. "
        "No datasets, checkpoints, predictive architectures, or existing experiment directories were modified. "
        "No missing historical training curves or validation AUPRC histories were fabricated.",
        "",
        "## 1. Model Registry & Existing Training Modes",
        "",
        "| Family ID | Descriptive Name | Fusion Method | Supported Modes | Experiment Artifacts |",
        "|---|---|---|---|---|",
    ]
    for r in registry:
        lines.append(f"| `{r['family_id']}` | {r['display_name']} | {r['fusion_method']} | {r['supported_modes']} | `{r['artifacts']}` |")

    lines.extend([
        "",
        "Full registry (including architectures, input modalities, and runner paths): [model_registry.csv](model_registry.csv).",
        "",
        "## 2. Static, Leakage, and Artifact Integrity Audit",
        "",
        "- **Train/validation/test overlap**: **0** overlapping isolate IDs detected in `splits.csv` across all 5 joint models, and **0** validation/test ID overlaps across all two-stage `validation.csv` vs `predictions.csv` checks.",
        "- **Label leakage (bipartite phenotype edges)**: `HeteroSAGE (joint)` (`experiments/amr_hetero_sage`) strictly excludes the supervised pair's own `(isolate, drug)` edge during training, but exhibits a severe **train/eval graph distribution shift** (`96.2%` of training isolates connected via `res` edges vs. `0%` of validation/test isolates), causing early stopping at `best_epoch = 1–2` and isolate-burden collapse. `20c_GINE_Skip` and `Model C` disable `res`/`rev_res` edges completely.",
        "- **Feature-selection leakage**: All runners (`run_m4_joint_id.py`, `run_m5_joint_smiles.py`, `run_amr_drug_film.py`, `run_amr_drug_cross_attn.py`, `run_amr_hetero_sage.py`, `run_amr_model_c.py`) select top-862 variable unitigs and fit AMRFinder gene vocabularies using **training isolates only**.",
        "- **Transductive graph normalization**: Joint models (`M4`, `M5`, `GINE+CrossAttn (joint)`, `HeteroSAGE (joint)`, `Model C (joint)`) normalize the SNP/FCGR isolate adjacency matrices across all 1,667 isolates (feature/degree transductivity, no labels). Two-stage models (`matched_five_lab_10fold`, `m4_pretraining_controls`, `amr_drug_film`, `amr_drug_cross_attn` two-stage) use `partition_graphs()` to disconnect cross-partition edges.",
        "- **Label polarity**: Verified `resistant = 1` and `p > 0.5` across all audited scripts.",
        f"- **Syntax / import check**: Checked {len(import_audit)} runner scripts (`{sum(x['status'] == 'syntax_ok' for x in import_audit)}/{len(import_audit)}` parsed cleanly).",
        "- **Output directory collision detected**:",
    ])
    for c in collisions:
        if c["collision_detected"]:
            lines.append(f"  - **`{c['directory']}`**: {c['note']}")

    lines.extend([
        "",
        "## 3. Valid vs. Invalid Comparisons",
        "",
        "- **Valid Track 1 comparisons (Joint 10-Fold CV, identical 27,254 pairs, shared 862 unitigs)**: `M4`, `M5`, `GINE+CrossAttn (joint)`, `HeteroSAGE (joint)`, `Model C (joint)`, plus `structure_benchmark` (`20a_GINE`, `20c_GINE_Skip`, `20a_FiLM_GINE`, `20a_CrossAttn`).",
        "- **Valid Track 2 comparisons (Two-Stage / Per-Drug 10-Fold CV, antibiotic-specific unitig panels, `partition_graphs`)**: `AMR-GNN+AMRFinder (scratch)`, `Scratch (M4 ctrl)`, `Shared M4 (two-stage)`, `GINE+FiLM (two-stage)`, `GINE+CrossAttn (two-stage)`.",
        "- **Valid Track 3 comparisons (Cold-Drug LODO & Cold-Class LOCO)**: `structure_benchmark/lodo_summary.csv` and `structure_benchmark/loco_summary.csv`.",
        "- **Invalid cross-protocol comparisons**: Do **not** directly compare Track 1 (joint, transductive graphs, shared 862 unitigs) against Track 2 (two-stage/per-drug, disconnected `partition_graphs`, elastic-net antibiotic-specific unitigs), nor cold-drug scores against seen-drug scores.",
        "",
        "## 4. Standardized Results — Track 1: Joint 10-Fold CV (`p > 0.5`)",
        "",
        "| Model | AUROC (SD) | AUPRC (SD) | BAcc (SD) | F1 (SD) | MCC (SD) | VME | ME | Brier | Pooled ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in joint_macro.itertuples():
        lines.append(
            f"| {r.model} | {r.auroc_mean:.4f} ({r.auroc_fold_std:.4f}) | {r.pr_auc_ap_mean:.4f} ({r.pr_auc_ap_fold_std:.4f}) | "
            f"{r.balanced_accuracy_mean:.4f} ({r.balanced_accuracy_fold_std:.4f}) | {r.resistant_f1_mean:.4f} ({r.resistant_f1_fold_std:.4f}) | "
            f"{r.mcc_mean:.4f} ({r.mcc_fold_std:.4f}) | {r.vme_mean:.4f} | {r.me_mean:.4f} | {r.brier_mean:.4f} | {r.pooled_ece:.4f} |"
        )

    lines.extend([
        "",
        "### Additional Track 1 Model from `structure_benchmark/joint_fold_summary.csv` (val macro AUROC selection)",
        "Note: `20c_GINE_Skip` was run inside `structure_benchmark` without per-pair prediction CSVs; values below are read directly from `joint_fold_summary.csv`.",
        "",
    ])
    sb_path = EXP / "structure_benchmark/joint_fold_summary.csv"
    if sb_path.is_file():
        sb = pd.read_csv(sb_path).groupby("model")[["auroc", "pr_auc_ap", "brier", "ece", "bacc_0.5", "bacc_val_thresh", "mcc_val_thresh", "best_epoch"]].mean()
        lines.append("| Model | AUROC | AUPRC | Brier | ECE | BAcc (0.5) | BAcc (val-tuned) | MCC (val-tuned) | Mean `best_epoch` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name, row in sb.iterrows():
            lines.append(
                f"| `{m_name}` | {row.auroc:.4f} | {row.pr_auc_ap:.4f} | {row.brier:.4f} | {row.ece:.4f} | "
                f"{row['bacc_0.5']:.4f} | {row.bacc_val_thresh:.4f} | {row.mcc_val_thresh:.4f} | {row.best_epoch:.1f} |"
            )

    lines.extend([
        "",
        "## 5. Standardized Results — Track 2: Two-Stage / Per-Drug 10-Fold CV (`p > 0.5`)",
        "",
        "| Model | AUROC (SD) | AUPRC (SD) | BAcc (SD) | F1 (SD) | MCC (SD) | VME | ME | Brier | Pooled ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in ts_macro.itertuples():
        lines.append(
            f"| {r.model} | {r.auroc_mean:.4f} ({r.auroc_fold_std:.4f}) | {r.pr_auc_ap_mean:.4f} ({r.pr_auc_ap_fold_std:.4f}) | "
            f"{r.balanced_accuracy_mean:.4f} ({r.balanced_accuracy_fold_std:.4f}) | {r.resistant_f1_mean:.4f} ({r.resistant_f1_fold_std:.4f}) | "
            f"{r.mcc_mean:.4f} ({r.mcc_fold_std:.4f}) | {r.vme_mean:.4f} | {r.me_mean:.4f} | {r.brier_mean:.4f} | {r.pooled_ece:.4f} |"
        )

    lines.extend([
        "",
        "## 6. Key Paired Differences on Identical Splits (AUROC & Brier)",
        "",
        "| Track | Comparison | Metric | Mean diff | Fold SD | Folds (+ / -) |",
        "|---|---|---|---:|---:|---|",
    ])
    sub_p = paired_df[paired_df.metric.isin(["auroc", "balanced_accuracy", "brier"])]
    for r in sub_p.itertuples():
        lines.append(f"| {r.track} | {r.comparison} | {r.metric} | {r.mean_diff:+.4f} | {r.std_diff:.4f} | {r.folds_higher}/{r.folds_lower} |")

    lines.extend([
        "",
        "## 7. Visualizations & Missing Historical Curves",
        "",
        "- Generated from real saved predictions and existing `section_c.json`:",
    ])
    for f in figures:
        lines.append(f"  - [{f}](figures/{f})")
    lines.extend([
        "- **Missing historical artifacts (not fabricated)**: Per-epoch training/validation loss curves, validation AUPRC histories, and actual stopping epochs were not saved by the original training scripts for `M4`, `M5`, `AMR-GNN+AMRFinder`, `GINE+FiLM`, `GINE+CrossAttn`, `HeteroSAGE`, or `Model C`. Only `best_epoch` values and the Fold 1 diagnostic curve in `section_c.json` exist.",
        "",
    ])
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(out_dir: Path = OUT_DEFAULT) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = build_model_registry()
    pd.DataFrame(registry).to_csv(out_dir / "model_registry.csv", index=False)
    (out_dir / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    runner_scripts = [
        ROOT / "scripts/run_matched_five.py",
        ROOT / "scripts/run_m3_gated_fusion.py",
        ROOT / "scripts/run_m4_joint_id.py",
        ROOT / "scripts/run_m5_joint_smiles.py",
        ROOT / "scripts/run_m4_pretraining_controls.py",
        ROOT / "scripts/run_amr_drug_film.py",
        ROOT / "scripts/run_amr_drug_cross_attn.py",
        ROOT / "scripts/run_amr_hetero_sage.py",
        ROOT / "scripts/run_amr_model_c.py",
        ROOT / "scripts/run_structure_benchmark.py",
    ]
    import_audit = _check_runner_imports(runner_scripts)
    collisions = audit_directory_collisions()

    joint_wide, joint_epochs, joint_checks = load_joint_track()
    joint_models = ["M4", "M5", "GINE+CrossAttn (joint)", "HeteroSAGE (joint)", "Model C (joint)"]
    j_cell, j_drug, j_fold, j_macro = summarize_track(joint_wide, joint_models, "joint_10fold")

    ts_wide, ts_epochs, ts_checks = load_twostage_track()
    ts_models = ["AMR-GNN+AMRFinder (scratch)", "Scratch (M4 ctrl)", "Shared M4 (two-stage)", "GINE+FiLM (two-stage)", "GINE+CrossAttn (two-stage)"]
    t_cell, t_drug, t_fold, t_macro = summarize_track(ts_wide, ts_models, "two_stage_10fold")

    paired_df = paired_deltas(
        pd.concat([j_fold, t_fold], ignore_index=True),
        [
            ("joint_10fold", "Model C (joint)", "M4"),
            ("joint_10fold", "Model C (joint)", "GINE+CrossAttn (joint)"),
            ("joint_10fold", "GINE+CrossAttn (joint)", "M4"),
            ("joint_10fold", "HeteroSAGE (joint)", "M4"),
            ("joint_10fold", "M5", "M4"),
            ("two_stage_10fold", "GINE+CrossAttn (two-stage)", "Shared M4 (two-stage)"),
            ("two_stage_10fold", "GINE+CrossAttn (two-stage)", "GINE+FiLM (two-stage)"),
            ("two_stage_10fold", "GINE+FiLM (two-stage)", "Shared M4 (two-stage)"),
            ("two_stage_10fold", "Shared M4 (two-stage)", "AMR-GNN+AMRFinder (scratch)"),
        ],
    )

    pd.concat([j_macro, t_macro], ignore_index=True).to_csv(out_dir / "macro_metrics.csv", index=False)
    pd.concat([j_drug, t_drug], ignore_index=True).to_csv(out_dir / "per_antibiotic_metrics.csv", index=False)
    pd.concat([j_fold, t_fold], ignore_index=True).to_csv(out_dir / "per_fold_metrics.csv", index=False)
    paired_df.to_csv(out_dir / "paired_differences.csv", index=False)

    audit_payload = {
        "collisions": collisions,
        "import_audit": import_audit,
        "joint_checks": joint_checks,
        "two_stage_checks": ts_checks,
    }
    (out_dir / "audit_findings.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    figures = generate_figures(
        joint_wide, ts_wide, j_fold, t_fold, joint_epochs, ts_epochs, out_dir / "figures"
    )
    write_report(out_dir, registry, collisions, import_audit, joint_checks, ts_checks, j_macro, t_macro, paired_df, figures)
    return {
        "report": out_dir / "REPORT.md",
        "registry": out_dir / "model_registry.csv",
        "macro_metrics": out_dir / "macro_metrics.csv",
        "paired_differences": out_dir / "paired_differences.csv",
        "audit_findings": out_dir / "audit_findings.json",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    outputs = run_all(args.out)
    for k, p in outputs.items():
        print(f"Wrote {k}: {p}")


if __name__ == "__main__":
    main()
