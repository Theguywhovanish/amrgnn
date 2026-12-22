"""Audit saved joint 10-fold CV predictions across M4, M5, and HeteroGraphSAGE."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__:
    from .analyze_m4_paired_predictions import scores
else:
    from analyze_m4_paired_predictions import scores


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
DEFAULT_OUT = EXPERIMENTS / "joint_prediction_audit_v2"
RUNS = {
    "M4": ("m4_joint_id_10fold_rerun", "fold_{:02d}_M4_predictions.csv"),
    "M5": ("m5_joint_smiles_10fold_rerun", "fold_{:02d}_M5_predictions.csv"),
    "HeteroSAGE": ("amr_hetero_sage", "task_{:02d}_predictions.csv"),
}
FOLDS = tuple(range(1, 11))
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
METRIC_LABELS = {
    "auroc": "AUROC",
    "pr_auc_ap": "AP (AUPRC)",
    "balanced_accuracy": "Balanced accuracy",
    "resistant_f1": "Resistant F1",
    "mcc": "MCC",
    "vme": "VME",
    "me": "ME",
    "brier": "Brier",
}
FOLDS_CSV_METRICS = (
    "auroc",
    "pr_auc_ap",
    "balanced_accuracy",
    "resistant_f1",
    "mcc",
    "vme",
    "me",
)
SEED = 422
DRAWS = 2000


def read_run(root: Path, model: str):
    """Load and validate one joint 10-fold experiment directory."""
    directory, pattern = RUNS[model]
    folder = root / directory
    if not folder.is_dir():
        raise ValueError(f"{model}: experiment directory does not exist: {folder}")
    digest = hashlib.sha256()

    def read(name: str) -> bytes:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"{model}: missing required file '{name}' in {folder}")
        raw = path.read_bytes()
        digest.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
        return raw

    def csv(name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(read(name)), dtype={"id": str}, keep_default_na=False)

    meta = {
        "model": model,
        "directory": directory,
        "evaluation_scope": "unknown",
        "split_seed": "unknown",
        "hyperparameters": "unknown",
        "device": "unknown",
        "max_epochs": "unknown",
        "early_stopping_patience": "unknown",
        "actual_stopping_epochs": "unknown",
        "training_metadata": "unknown",
    }
    if (folder / "manifest.json").exists():
        manifest = json.loads(read("manifest.json"))
        if manifest.get("mode") != "joint" or manifest.get("status") != "complete":
            raise ValueError(
                f"{model}: manifest.json must have mode='joint' and status='complete' "
                f"(found mode={manifest.get('mode')!r}, status={manifest.get('status')!r})"
            )
        meta["split_seed"] = manifest.get("split_seed", "unknown")
        meta["evaluation_scope"] = manifest.get("evaluation_scope", "unknown")
        meta["device"] = manifest.get("device", "unknown")
        meta["hyperparameters"] = manifest.get("hyperparameters", "unknown")
        meta["max_epochs"] = manifest.get("max_epochs", "unknown")
        meta["actual_stopping_epochs"] = manifest.get("actual_stopping_epochs", "unknown")
        meta["early_stopping_patience"] = manifest.get("patience", "unknown")
        if "elapsed_seconds" in manifest:
            meta["training_metadata"] = {
                "elapsed_seconds": manifest["elapsed_seconds"],
                "manifest_present": True,
            }

    files = {i: pattern.format(i) for i in FOLDS}
    found = {p.name for p in folder.glob("*_predictions.csv")}
    if found != set(files.values()):
        missing = sorted(set(files.values()) - found)
        extra = sorted(found - set(files.values()))
        raise ValueError(
            f"{model}: prediction files mismatch (missing={missing}, unexpected={extra})"
        )

    splits_df = csv("splits.csv")
    if not {"id", "test_fold"}.issubset(splits_df.columns):
        raise ValueError(f"{model}: splits.csv missing required columns ['id', 'test_fold']")
    splits_df["test_fold"] = pd.to_numeric(splits_df["test_fold"], errors="raise")
    split = splits_df.set_index("id")["test_fold"]
    if not split.index.is_unique:
        raise ValueError(f"{model}: duplicate isolate IDs in splits.csv")

    data = pd.concat([csv(name).assign(fold=i) for i, name in files.items()], ignore_index=True)
    if data.empty or not {"id", "drug", "label", "probability"}.issubset(data.columns):
        raise ValueError(f"{model}: prediction files missing required columns ['id', 'drug', 'label', 'probability']")
    if data["id"].str.strip().eq("").any() or data["drug"].str.strip().eq("").any():
        raise ValueError(f"{model}: blank isolate or antibiotic identifier in prediction files")
    if data.duplicated(["id", "drug"]).any():
        n_dup = int(data.duplicated(["id", "drug"]).sum())
        raise ValueError(f"{model}: found {n_dup} duplicate (id, drug) held-out pairs")
    if set(split.index) != set(data.id) or not data.id.map(split).eq(data.fold).all():
        raise ValueError(f"{model}: test fold membership in predictions differs from splits.csv")

    data["label"] = pd.to_numeric(data.label, errors="raise")
    data["probability"] = pd.to_numeric(data.probability, errors="raise")
    if not data.label.isin([0, 1]).all():
        raise ValueError(f"{model}: non-binary labels found in prediction files")
    if not np.isfinite(data.probability).all() or not data.probability.between(0.0, 1.0).all():
        raise ValueError(f"{model}: invalid probabilities (non-finite or outside [0, 1])")
    data["label"] = data["label"].astype(int)

    saved = csv("folds.csv").rename(columns={"antibiotic": "drug"})
    expected = "AMRHeteroSAGE (joint)" if model == "HeteroSAGE" else model
    if not saved.model.eq(expected).all():
        raise ValueError(f"{model}: unexpected model names in folds.csv (expected {expected!r})")
    saved = saved.set_index(["fold", "drug"]).sort_index()
    if not saved.index.is_unique:
        raise ValueError(f"{model}: duplicate (fold, drug) rows in folds.csv")
    missing_cols = [c for c in (*FOLDS_CSV_METRICS, "best_epoch", "test_n") if c not in saved.columns]
    if missing_cols:
        raise ValueError(f"{model}: folds.csv missing required metric columns: {missing_cols}")

    labels = data.groupby(["fold", "drug"]).label
    if data.drug.nunique() != 18 or len(labels) != 18 * len(FOLDS) or labels.nunique().min() != 2:
        raise ValueError(
            f"{model}: requires 18 antibiotics × 10 folds with both classes present in all 180 cells"
        )
    if len(saved) != 18 * len(FOLDS) or not labels.size().equals(saved.test_n):
        raise ValueError(f"{model}: sample counts in prediction files differ from folds.csv test_n")
    if (saved.best_epoch < 1).any() or not saved.best_epoch.groupby(level="fold").nunique().eq(1).all():
        raise ValueError(f"{model}: invalid or inconsistent best_epoch per fold in folds.csv")

    fold_epochs = {
        int(f): int(saved.loc[f, "best_epoch"].iloc[0])
        for f in FOLDS
    }
    meta["best_checkpoint_epochs_by_fold"] = fold_epochs
    meta["best_checkpoint_epoch_summary"] = {
        "min": min(fold_epochs.values()),
        "max": max(fold_epochs.values()),
        "median": float(np.median(list(fold_epochs.values()))),
    }
    meta["sha256"] = digest.hexdigest()
    meta["splits"] = split.sort_index()
    return data.set_index(["fold", "drug", "id"]).sort_index(), saved, meta


def load_matched(root: Path):
    """Load all models and assert identical splits, held-out pairs, and labels."""
    saved, sources = {}, {}
    matched = None
    ref_splits = None
    for model in RUNS:
        data, saved[model], meta = read_run(root, model)
        splits = meta.pop("splits")
        if matched is None:
            matched = data[["label"]].copy()
            ref_splits = splits
        else:
            if not splits.equals(ref_splits):
                raise ValueError(f"{model}: splits.csv fold assignments differ from M4")
            if not data.label.equals(matched.label):
                raise ValueError(f"{model}: held-out pairs, folds, or labels differ from M4")
        matched[model] = data.probability
        sources[model] = meta
    return matched.reset_index(), saved, sources


def paired_estimates(data: pd.DataFrame, saved: dict, draws: int = DRAWS):
    """Compute macro-averaged metrics and paired isolate-cluster Bayesian bootstrap draws."""
    rng = np.random.default_rng(SEED)
    drugs = sorted(data.drug.unique())
    n_drugs = len(drugs)
    n_folds = len(FOLDS)
    total = {name: np.zeros((draws + 1, len(METRICS))) for name in RUNS}
    by_drug = {(name, drug): np.zeros((draws + 1, len(METRICS))) for name in RUNS for drug in drugs}
    by_fold = {name: np.zeros((n_folds, len(METRICS))) for name in RUNS}

    for fold_idx, (fold, test) in enumerate(data.groupby("fold")):
        ids = pd.Index(test.id.unique())
        # Normalized exponential weights give a Bayesian bootstrap within each held-out fold.
        weights = rng.exponential(size=(draws + 1, len(ids)))
        weights[0] = 1.0
        groups = test.groupby("drug")
        for model in RUNS:
            fold_scores = np.zeros_like(total[model])
            for drug, group in groups:
                estimates = scores(
                    group.label.to_numpy(),
                    group[model].to_numpy(),
                    weights[:, ids.get_indexer(group.id)],
                    metrics=METRICS,
                )
                reference = saved[model].loc[(fold, drug)]
                for column, metric in enumerate(METRICS):
                    if metric not in FOLDS_CSV_METRICS:
                        continue
                    if not np.isclose(estimates[0, column], float(reference[metric]), rtol=0, atol=1e-6):
                        raise ValueError(
                            f"{model} fold {fold} {drug} {metric}: recomputed {estimates[0, column]:.8f} "
                            f"differs from folds.csv {float(reference[metric]):.8f}"
                        )
                by_drug[model, drug] += estimates / n_folds
                fold_scores += estimates / n_drugs
            by_fold[model][fold_idx] = fold_scores[0]
            total[model] += fold_scores / n_folds

    return total, by_fold, by_drug


def compute_calibration(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute pooled & macro calibration metrics, 10 fixed bins, and per-fold diagnostics."""
    bin_rows = []
    cal_rows = []
    fold_rows = []

    for model in RUNS:
        probs = data[model].to_numpy()
        labels = data["label"].to_numpy()
        bins = np.minimum((probs * 10).astype(int), 9)
        ece = 0.0
        mce = 0.0
        n_total = len(probs)
        for index in range(10):
            mask = bins == index
            count = int(mask.sum())
            end = "]" if index == 9 else ")"
            interval = f"[{index / 10:.1f}, {(index + 1) / 10:.1f}{end}"
            if count == 0:
                bin_rows.append({
                    "model": model,
                    "bin_index": index,
                    "score_range": interval,
                    "pairs": 0,
                    "mean_score": np.nan,
                    "observed_fraction": np.nan,
                    "abs_calibration_error": np.nan,
                })
                continue
            mean_p = float(probs[mask].mean())
            obs_rate = float(labels[mask].mean())
            abs_err = abs(obs_rate - mean_p)
            ece += (count / n_total) * abs_err
            mce = max(mce, abs_err)
            bin_rows.append({
                "model": model,
                "bin_index": index,
                "score_range": interval,
                "pairs": count,
                "mean_score": mean_p,
                "observed_fraction": obs_rate,
                "abs_calibration_error": abs_err,
            })

        pred_pos = probs > 0.5
        cal_rows.append({
            "model": model,
            "scope": "pooled",
            "n_pairs": n_total,
            "ece": float(ece),
            "mce": float(mce),
            "brier": float(np.mean(np.square(probs - labels))),
            "mean_pred_prob": float(probs.mean()),
            "observed_pos_prop": float(labels.mean()),
            "predicted_pos_prop": float(pred_pos.mean()),
            "mean_signed_error": float(np.mean(probs - labels)),
            "prob_std": float(np.std(probs)),
            "prob_min": float(probs.min()),
            "prob_max": float(probs.max()),
        })

        fold_eces, fold_mces, fold_briers = [], [], []
        for fold, test in data.groupby("fold"):
            p_fold = test[model].to_numpy()
            y_fold = test["label"].to_numpy()
            b_fold = np.minimum((p_fold * 10).astype(int), 9)
            f_ece = 0.0
            f_mce = 0.0
            for idx_b in range(10):
                m_b = b_fold == idx_b
                if m_b.any():
                    err_b = abs(float(y_fold[m_b].mean()) - float(p_fold[m_b].mean()))
                    f_ece += (int(m_b.sum()) / len(p_fold)) * err_b
                    f_mce = max(f_mce, err_b)
            fold_eces.append(f_ece)
            fold_mces.append(f_mce)
            fold_briers.append(float(np.mean(np.square(p_fold - y_fold))))

            n_pred_pos = int((p_fold > 0.5).sum())
            n_fold = len(p_fold)
            single_class = (n_pred_pos == 0) or (n_pred_pos == n_fold)
            fold_rows.append({
                "model": model,
                "fold": int(fold),
                "n_pairs": n_fold,
                "ece": float(f_ece),
                "mce": float(f_mce),
                "brier": float(np.mean(np.square(p_fold - y_fold))),
                "min_prob": float(p_fold.min()),
                "max_prob": float(p_fold.max()),
                "mean_prob": float(p_fold.mean()),
                "prob_std": float(np.std(p_fold)),
                "observed_pos_prop": float(y_fold.mean()),
                "predicted_pos_prop": float(n_pred_pos / n_fold),
                "prop_diff_pred_minus_obs": float((n_pred_pos / n_fold) - y_fold.mean()),
                "mean_signed_error": float(np.mean(p_fold - y_fold)),
                "predicted_pos_count": n_pred_pos,
                "single_class_flag": single_class,
                "single_class_type": (
                    "all_negative" if n_pred_pos == 0 else ("all_positive" if n_pred_pos == n_fold else "none")
                ),
            })

        cal_rows.append({
            "model": model,
            "scope": "macro_fold",
            "n_pairs": n_total,
            "ece": float(np.mean(fold_eces)),
            "mce": float(np.mean(fold_mces)),
            "brier": float(np.mean(fold_briers)),
            "mean_pred_prob": float(np.mean([r["mean_prob"] for r in fold_rows if r["model"] == model])),
            "observed_pos_prop": float(np.mean([r["observed_pos_prop"] for r in fold_rows if r["model"] == model])),
            "predicted_pos_prop": float(np.mean([r["predicted_pos_prop"] for r in fold_rows if r["model"] == model])),
            "mean_signed_error": float(np.mean([r["mean_signed_error"] for r in fold_rows if r["model"] == model])),
            "prob_std": float(np.mean([r["prob_std"] for r in fold_rows if r["model"] == model])),
            "prob_min": float(probs.min()),
            "prob_max": float(probs.max()),
        })

    return pd.DataFrame(bin_rows), pd.DataFrame(cal_rows), pd.DataFrame(fold_rows)


def build_metric_tables(total: dict, by_fold: dict, by_drug: dict, saved: dict, fold_cal: pd.DataFrame, drugs: list[str]):
    """Construct overall_metrics.csv, per_antibiotic_metrics.csv, per_fold_metrics.csv, and paired_comparisons.csv."""
    overall_rows = []
    for model in RUNS:
        low, high = np.quantile(total[model][1:], [0.025, 0.975], axis=0)
        for idx, metric in enumerate(METRICS):
            fold_vals = by_fold[model][:, idx]
            overall_rows.append({
                "model": model,
                "metric": metric,
                "macro_estimate": float(total[model][0, idx]),
                "ci_lower_95": float(low[idx]),
                "ci_upper_95": float(high[idx]),
                "fold_median": float(np.median(fold_vals)),
                "fold_std": float(np.std(fold_vals, ddof=1)),
            })
    overall_df = pd.DataFrame(overall_rows)

    per_drug_rows = []
    for model in RUNS:
        for drug in drugs:
            arr = by_drug[model, drug]
            low, high = np.quantile(arr[1:], [0.025, 0.975], axis=0)
            for idx, metric in enumerate(METRICS):
                per_drug_rows.append({
                    "model": model,
                    "antibiotic": drug,
                    "metric": metric,
                    "estimate": float(arr[0, idx]),
                    "ci_lower_95": float(low[idx]),
                    "ci_upper_95": float(high[idx]),
                })
    per_drug_df = pd.DataFrame(per_drug_rows)

    fold_cal_idx = fold_cal.set_index(["model", "fold"])
    per_fold_rows = []
    for model in RUNS:
        for fold_idx, fold in enumerate(FOLDS):
            epoch = int(saved[model].loc[fold, "best_epoch"].iloc[0])
            fc = fold_cal_idx.loc[(model, fold)]
            row = {
                "model": model,
                "fold": fold,
                "best_epoch": epoch,
                "n_pairs": int(fc.n_pairs),
                "observed_pos_prop": float(fc.observed_pos_prop),
                "predicted_pos_prop": float(fc.predicted_pos_prop),
                "single_class_flag": bool(fc.single_class_flag),
                "single_class_type": fc.single_class_type,
                "ece": float(fc.ece),
                "mce": float(fc.mce),
            }
            for idx, metric in enumerate(METRICS):
                row[metric] = float(by_fold[model][fold_idx, idx])
            per_fold_rows.append(row)
    per_fold_df = pd.DataFrame(per_fold_rows)

    paired_rows = []
    pairs_spec = [
        ("HeteroSAGE - M4", "HeteroSAGE", "M4"),
        ("HeteroSAGE - M5", "HeteroSAGE", "M5"),
        ("M5 - M4", "M5", "M4"),
    ]
    for comp_name, lhs, rhs in pairs_spec:
        diff_draws = total[lhs] - total[rhs]
        low, high = np.quantile(diff_draws[1:], [0.025, 0.975], axis=0)
        fold_diffs = by_fold[lhs] - by_fold[rhs]
        for idx, metric in enumerate(METRICS):
            fd = fold_diffs[:, idx]
            paired_rows.append({
                "scope": "overall",
                "antibiotic": "ALL",
                "comparison": comp_name,
                "metric": metric,
                "mean_diff": float(diff_draws[0, idx]),
                "median_fold_diff": float(np.median(fd)),
                "fold_diff_std": float(np.std(fd, ddof=1)),
                "ci_lower_95": float(low[idx]),
                "ci_upper_95": float(high[idx]),
                "folds_higher": int((fd > 0).sum()),
                "folds_lower": int((fd < 0).sum()),
                "folds_tied": int((fd == 0).sum()),
            })
        for drug in drugs:
            d_draws = by_drug[lhs, drug] - by_drug[rhs, drug]
            d_low, d_high = np.quantile(d_draws[1:], [0.025, 0.975], axis=0)
            for idx, metric in enumerate(METRICS):
                paired_rows.append({
                    "scope": "per_antibiotic",
                    "antibiotic": drug,
                    "comparison": comp_name,
                    "metric": metric,
                    "mean_diff": float(d_draws[0, idx]),
                    "median_fold_diff": np.nan,
                    "fold_diff_std": np.nan,
                    "ci_lower_95": float(d_low[idx]),
                    "ci_upper_95": float(d_high[idx]),
                    "folds_higher": np.nan,
                    "folds_lower": np.nan,
                    "folds_tied": np.nan,
                })
    paired_df = pd.DataFrame(paired_rows)
    return overall_df, per_drug_df, per_fold_df, paired_df


def _save_fig_atomic(fig, destination: Path) -> None:
    import matplotlib.pyplot as plt

    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        fig.savefig(staged, dpi=150)
        plt.close(fig)
        staged.replace(destination)


def generate_plots(
    data: pd.DataFrame,
    cal_bins: pd.DataFrame,
    cal_df: pd.DataFrame,
    fold_cal: pd.DataFrame,
    overall_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Generate reliability diagram, probability distribution, fold comparison, and metric comparison plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"M4": "#1f77b4", "M5": "#ff7f0e", "HeteroSAGE": "#d62728"}
    pooled_cal = cal_df[cal_df.scope == "pooled"].set_index("model")

    # 1. Reliability diagram
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#444444", linewidth=1.2, label="Perfect calibration")
    for model in RUNS:
        sub = cal_bins[(cal_bins.model == model) & (cal_bins.pairs > 0)].sort_values("bin_index")
        s = pooled_cal.loc[model]
        ax.plot(
            sub.mean_score,
            sub.observed_fraction,
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            color=colors[model],
            label=f"{model} (ECE={s['ece']:.4f}, MCE={s['mce']:.4f}, Brier={s['brier']:.4f})",
        )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed resistant proportion")
    ax.set_title("Reliability Diagram (Pooled Held-Out Pairs)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    _save_fig_atomic(fig, out_dir / "reliability_diagram.png")

    # 2. Probability distribution histograms
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True, dpi=150)
    bin_edges = np.linspace(0.0, 1.0, 21)
    for ax_i, model in zip(axes, RUNS):
        p = data[model].to_numpy()
        s = pooled_cal.loc[model]
        ax_i.hist(p, bins=bin_edges, color=colors[model], alpha=0.85, edgecolor="white")
        ax_i.axvline(0.5, color="#222222", linestyle="--", linewidth=1.0, label="Threshold 0.5")
        ax_i.set_title(f"{model}\nmean={s['mean_pred_prob']:.3f}, std={s['prob_std']:.3f}")
        ax_i.set_xlabel("Predicted probability")
        ax_i.grid(True, alpha=0.25)
    axes[0].set_ylabel("Pair count")
    fig.suptitle("Predicted Probability Distributions Across All Held-Out Pairs", y=1.02)
    fig.tight_layout()
    _save_fig_atomic(fig, out_dir / "probability_distribution.png")

    # 3. Observed vs predicted positive proportions by fold
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    obs_by_fold = fold_cal[fold_cal.model == "M4"].sort_values("fold")
    ax.plot(obs_by_fold.fold, obs_by_fold.observed_pos_prop, color="#111111", linestyle="--", marker="s", linewidth=2.0, label="Observed resistant")
    for model in RUNS:
        sub = fold_cal[fold_cal.model == model].sort_values("fold")
        ax.plot(sub.fold, sub.predicted_pos_prop, color=colors[model], marker="o", linewidth=1.8, label=f"{model} predicted (p > 0.5)")
        flagged = sub[sub.single_class_flag]
        if not flagged.empty:
            ax.scatter(flagged.fold, flagged.predicted_pos_prop, s=110, facecolors="none", edgecolors="#000000", linewidths=1.8, zorder=5)
    ax.set_xticks(list(FOLDS))
    ax.set_xlabel("Held-out CV fold")
    ax.set_ylabel("Positive proportion")
    ax.set_ylim(-0.05, 1.02)
    ax.set_title("Observed vs Predicted Positive Proportions by Fold (Circled = Single-Class)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    _save_fig_atomic(fig, out_dir / "fold_comparison.png")

    # 4. Metric comparison & calibration error chart
    fig, (ax_perf, ax_cal) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=150)
    perf_metrics = ["auroc", "pr_auc_ap", "balanced_accuracy", "resistant_f1", "mcc"]
    x_pos = np.arange(len(perf_metrics))
    width = 0.25
    ov_idx = overall_df.set_index(["model", "metric"])
    for i, model in enumerate(RUNS):
        vals = [float(ov_idx.loc[(model, m), "macro_estimate"]) for m in perf_metrics]
        errs_lo = [vals[j] - float(ov_idx.loc[(model, m), "ci_lower_95"]) for j, m in enumerate(perf_metrics)]
        errs_hi = [float(ov_idx.loc[(model, m), "ci_upper_95"]) - vals[j] for j, m in enumerate(perf_metrics)]
        ax_perf.bar(x_pos + (i - 1) * width, vals, width=width, color=colors[model], alpha=0.9, label=model, yerr=[errs_lo, errs_hi], capsize=3)
    ax_perf.set_xticks(x_pos)
    ax_perf.set_xticklabels([METRIC_LABELS[m] for m in perf_metrics], rotation=20, ha="right")
    ax_perf.set_ylim(0.0, 1.02)
    ax_perf.set_ylabel("Macro-averaged score")
    ax_perf.set_title("Performance Metrics (95% Bootstrap CI)")
    ax_perf.grid(True, axis="y", alpha=0.25)
    ax_perf.legend(fontsize=8.5)

    cal_metrics = ["ece", "mce", "brier"]
    x_cal = np.arange(len(cal_metrics))
    for i, model in enumerate(RUNS):
        vals = [float(pooled_cal.loc[model, m]) for m in cal_metrics]
        ax_cal.bar(x_cal + (i - 1) * width, vals, width=width, color=colors[model], alpha=0.9, label=model)
    ax_cal.set_xticks(x_cal)
    ax_cal.set_xticklabels(["Pooled ECE", "Pooled MCE", "Pooled Brier"])
    ax_cal.set_ylabel("Error (lower is better)")
    ax_cal.set_title("Calibration & Probability Error Comparison")
    ax_cal.grid(True, axis="y", alpha=0.25)
    ax_cal.legend(fontsize=8.5)

    fig.tight_layout()
    _save_fig_atomic(fig, out_dir / "metric_comparison.png")


def _dynamic_report(
    data: pd.DataFrame,
    overall_df: pd.DataFrame,
    per_fold_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    cal_bins: pd.DataFrame,
    fold_cal: pd.DataFrame,
    sources: dict,
) -> str:
    """Build Markdown report dynamically from computed audit results without hardcoded values."""
    ov = overall_df.set_index(["model", "metric"])
    paired_ov = paired_df[paired_df.scope == "overall"].set_index(["comparison", "metric"])
    pooled_cal = cal_df[cal_df.scope == "pooled"].set_index("model")
    macro_cal = cal_df[cal_df.scope == "macro_fold"].set_index("model")

    lines = [
        "# Joint Prediction Audit (v2): M4, M5, and HeteroGraphSAGE",
        "",
        f"Audited **{len(data):,}** matched held-out `(isolate, drug)` pairs from **{data.id.nunique():,}** isolates "
        f"across **{data.drug.nunique()}** antibiotics and **{len(FOLDS)}** isolate-level CV folds. "
        "All three experiments were verified to have identical `splits.csv` assignments, identical held-out pairs, "
        "identical binary labels, zero duplicate pairs, both classes present in all 180 `(fold, drug)` cells, "
        f"and agreement within 1e-6 on {len(FOLDS_CSV_METRICS)} metrics per cell, including average precision.",
        "",
        "## 1. Overall Performance (Macro-Averaged: 18 Drugs × 10 Folds)",
        "",
        f"Derived estimates with 95% paired isolate-cluster Bayesian bootstrap intervals ({DRAWS:,} draws per fold, seed {SEED}). "
        "Threshold-dependent metrics use `p > 0.5`. Lower `VME`, `ME`, and `Brier` are better.",
        "",
        "| Model | AUROC | AP (AUPRC) | Balanced accuracy | Resistant F1 | MCC | VME | ME | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in RUNS:
        cells = []
        for metric in METRICS:
            r = ov.loc[(model, metric)]
            cells.append(f"{r.macro_estimate:.4f} [{r.ci_lower_95:.4f}, {r.ci_upper_95:.4f}]")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 2. Paired Statistical Comparisons",
        "",
        "Paired differences across the identical 18 drugs × 10 folds. `Folds (+/-)` reports how many of the 10 folds "
        "had positive vs. negative differences. **Limitation**: Bootstrap intervals quantify finite-sample isolate variability "
        "conditional on the saved fold predictions and exclude retraining, initialization, and split variability.",
        "",
        "| Comparison | Metric | Mean diff | Median fold diff | Fold SD | 95% Bootstrap CI | Folds (+/-/=) |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for comp in ("HeteroSAGE - M4", "HeteroSAGE - M5", "M5 - M4"):
        for metric in METRICS:
            r = paired_ov.loc[(comp, metric)]
            lines.append(
                f"| {comp} | {METRIC_LABELS[metric]} | {r.mean_diff:+.4f} | {r.median_fold_diff:+.4f} | "
                f"{r.fold_diff_std:.4f} | [{r.ci_lower_95:+.4f}, {r.ci_upper_95:+.4f}] | "
                f"{int(r.folds_higher)}/{int(r.folds_lower)}/{int(r.folds_tied)} |"
            )

    lines.extend([
        "",
        "## 3. Calibration Analysis (Pooled vs. Macro-Fold)",
        "",
        f"Pooled statistics weight all {len(data):,} pairs equally. The macro-fold average gives equal weight to each fold. "
        "Plots: [reliability_diagram.png](reliability_diagram.png), [probability_distribution.png](probability_distribution.png), "
        "[fold_comparison.png](fold_comparison.png), [metric_comparison.png](metric_comparison.png).",
        "",
        "| Model | Scope | ECE | MCE | Brier | Mean prob | Observed + | Predicted + | Mean signed err | Prob SD | Range |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for model in RUNS:
        for scope_name, table in (("pooled", pooled_cal), ("macro_fold", macro_cal)):
            s = table.loc[model]
            lines.append(
                f"| {model} | {scope_name} | {s['ece']:.4f} | {s['mce']:.4f} | {s['brier']:.4f} | "
                f"{s['mean_pred_prob']:.4f} | {s['observed_pos_prop']:.2%} | {s['predicted_pos_prop']:.2%} | "
                f"{s['mean_signed_error']:+.4f} | {s['prob_std']:.4f} | [{s['prob_min']:.4f}, {s['prob_max']:.4f}] |"
            )

    lines.extend([
        "",
        "### Calibration by Fixed 0.1-Width Bins (Pooled)",
        "",
        "| Model | Bin | Pairs | Mean score | Observed fraction | Abs error |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in cal_bins.itertuples():
        if row.pairs == 0:
            continue
        lines.append(
            f"| {row.model} | {row.score_range} | {row.pairs:,} | "
            f"{row.mean_score:.4f} | {row.observed_fraction:.4f} | {row.abs_calibration_error:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Per-Fold Diagnostics and Automated Anomaly Detection",
        "",
        "Note: `best_epoch` is the checkpoint epoch selected on validation loss, **not** necessarily the stopping epoch "
        "or total training duration (`actual_stopping_epochs`, `max_epochs`, and `early_stopping_patience` are marked `unknown` when unrecorded).",
        "",
        "| Model | Fold | Best epoch | AUROC | AP | Balanced acc | Resistant F1 | MCC | VME | ME | Brier | Observed + | Predicted + | Flag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in per_fold_df.itertuples():
        flag = f"SINGLE_CLASS ({row.single_class_type})" if row.single_class_flag else "ok"
        lines.append(
            f"| {row.model} | {row.fold} | {row.best_epoch} | "
            f"{row.auroc:.4f} | {row.pr_auc_ap:.4f} | {row.balanced_accuracy:.4f} | {row.resistant_f1:.4f} | "
            f"{row.mcc:.4f} | {row.vme:.4f} | {row.me:.4f} | {row.brier:.4f} | "
            f"{row.observed_pos_prop:.2%} | {row.predicted_pos_prop:.2%} | {flag} |"
        )

    # Dynamically summarize anomalies and checkpoint distributions across models.
    lines.extend(["", "### Automated Fold & Checkpoint Summary", ""])
    for model in RUNS:
        sub_fold = per_fold_df[per_fold_df.model == model]
        sub_cal = fold_cal[fold_cal.model == model]
        epochs = sub_fold.best_epoch.to_numpy()
        single_folds = sub_cal[sub_cal.single_class_flag]
        # Flag folds where predicted positive rate deviates from observed by > 15 percentage points.
        skewed = sub_cal[sub_cal.prop_diff_pred_minus_obs.abs() > 0.15]
        s_pool = pooled_cal.loc[model]
        lines.append(f"- **{model}**:")
        lines.append(
            f"  - Recorded `best_epoch` across 10 folds: min={int(epochs.min())}, median={float(np.median(epochs)):.1f}, "
            f"max={int(epochs.max())}."
        )
        lines.append(
            f"  - Pooled probability range `[{s_pool['prob_min']:.4f}, {s_pool['prob_max']:.4f}]` "
            f"(std={s_pool['prob_std']:.4f}, mean signed error={s_pool['mean_signed_error']:+.4f})."
        )
        if single_folds.empty:
            lines.append("  - Single-class prediction folds at `p > 0.5`: none.")
        else:
            for r in single_folds.itertuples():
                f_perf = sub_fold[sub_fold.fold == r.fold].iloc[0]
                lines.append(
                    f"  - Single-class prediction fold detected: **Fold {int(r.fold)}** (`{r.single_class_type}`, "
                    f"pred+={r.predicted_pos_prop:.2%} vs obs+={r.observed_pos_prop:.2%}, "
                    f"prob range `[{r.min_prob:.4f}, {r.max_prob:.4f}]`, `best_epoch={int(f_perf.best_epoch)}`, "
                    f"AUROC={f_perf.auroc:.4f}, AP={f_perf.pr_auc_ap:.4f}, Balanced acc={f_perf.balanced_accuracy:.4f}, "
                    f"Resistant F1={f_perf.resistant_f1:.4f}, MCC={f_perf.mcc:.4f})."
                )
        if skewed.empty:
            lines.append("  - Folds with `|predicted+ - observed+| > 15%`: none.")
        else:
            skew_desc = ", ".join(
                f"Fold {int(r.fold)} ({r.prop_diff_pred_minus_obs:+.2%})"
                for r in skewed.itertuples()
            )
            lines.append(f"  - Folds with `|predicted+ - observed+| > 15%`: {skew_desc}.")

    # Dynamic Scientific Interpretation
    m4_auc = ov.loc[("M4", "auroc"), "macro_estimate"]
    m5_auc = ov.loc[("M5", "auroc"), "macro_estimate"]
    hs_auc = ov.loc[("HeteroSAGE", "auroc"), "macro_estimate"]
    hs_brier = pooled_cal.loc["HeteroSAGE", "brier"]
    hs_ece = pooled_cal.loc["HeteroSAGE", "ece"]
    m4_ece = pooled_cal.loc["M4", "ece"]
    m5_ece = pooled_cal.loc["M5", "ece"]
    hs_m4_auc = paired_ov.loc[("HeteroSAGE - M4", "auroc")]
    hs_m5_auc = paired_ov.loc[("HeteroSAGE - M5", "auroc")]
    m5_m4_auc = paired_ov.loc[("M5 - M4", "auroc")]
    hs_max_epoch = int(per_fold_df[per_fold_df.model == "HeteroSAGE"].best_epoch.max())
    hs_signed = pooled_cal.loc["HeteroSAGE", "mean_signed_error"]

    lines.extend([
        "",
        "## 5. Scientific Interpretation",
        "",
        "### A. Confirmed Observations",
        f"- Macro-averaged AUROC is `{m4_auc:.4f}` for M4, `{m5_auc:.4f}` for M5, and `{hs_auc:.4f}` for HeteroSAGE.",
        f"- Pooled ECE was {m4_ece:.4f} for M4, {m5_ece:.4f} for M5 and {hs_ece:.4f} for HeteroSAGE. HeteroSAGE had a Brier score of {hs_brier:.4f} and a mean signed error of {hs_signed:+.4f}.",
        f"- The latest selected HeteroSAGE checkpoint across the ten folds was epoch {hs_max_epoch}.",
        "",
        "### B. Statistically Supported Differences (Conditional on Saved Predictions)",
        f"- `HeteroSAGE - M4` macro AUROC difference is `{hs_m4_auc.mean_diff:+.4f}` (95% CI `[{hs_m4_auc.ci_lower_95:+.4f}, {hs_m4_auc.ci_upper_95:+.4f}]`, higher/lower folds `{int(hs_m4_auc.folds_higher)}/{int(hs_m4_auc.folds_lower)}`).",
        f"- `HeteroSAGE - M5` macro AUROC difference is `{hs_m5_auc.mean_diff:+.4f}` (95% CI `[{hs_m5_auc.ci_lower_95:+.4f}, {hs_m5_auc.ci_upper_95:+.4f}]`, higher/lower folds `{int(hs_m5_auc.folds_higher)}/{int(hs_m5_auc.folds_lower)}`).",
        f"- `M5 - M4` macro AUROC difference is `{m5_m4_auc.mean_diff:+.4f}` (95% CI `[{m5_m4_auc.ci_lower_95:+.4f}, {m5_m4_auc.ci_upper_95:+.4f}]`, higher/lower folds `{int(m5_m4_auc.folds_higher)}/{int(m5_m4_auc.folds_lower)}`).",
        "",
        "### C. Unverified Explanations",
        "- Saved probabilities alone cannot explain checkpoint selection or distinguish mechanisms behind the observed scores.",
        "",
        "### D. Missing Evidence",
        "- The audit uses recorded metadata for training duration. A selected checkpoint alone does not identify the stopping epoch.",
        "- Unitig selection lists and exact per-fold feature masks are not stored inside the prediction directories, so unitig consistency across experiments cannot be verified from these artifacts alone.",
        "- Retraining seeds across multiple initializations are absent (single seed per fold).",
        "",
        "### E. Limitations of the Current Evaluation",
        "- Bayesian bootstrap intervals quantify finite-sample isolate uncertainty conditional on fixed saved checkpoints; they do not capture model retraining variance.",
        "- M4/M5 and HeteroSAGE use different graph/training formulations (e.g. HeteroSAGE uses transductive isolate kNN + training-set bipartite edges), so observed differences are associative, not causal.",
        "",
        "## 6. Experimental Provenance",
        "",
        "| Model | Directory | Scope | Split seed | Device | Best epoch (min/med/max) | Stopping / Max / Patience | Input SHA-256 |",
        "|---|---|---|---:|---|---|---|---|",
    ])
    for model, meta in sources.items():
        ep = meta["best_checkpoint_epoch_summary"]
        ep_str = f"{ep['min']} / {ep['median']:.1f} / {ep['max']}"
        stop_str = f"{meta['actual_stopping_epochs']} / {meta['max_epochs']} / {meta['early_stopping_patience']}"
        lines.append(
            f"| {model} | `{meta['directory']}` | `{meta['evaluation_scope']}` | {meta['split_seed']} | "
            f"`{meta['device']}` | {ep_str} | `{stop_str}` | `{meta['sha256']}` |"
        )
    return "\n".join(lines) + "\n"


def _atomic_write_text(destination: Path, text: str) -> None:
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        staged.write_text(text, encoding="utf-8")
        staged.replace(destination)


def run_audit(root: Path = EXPERIMENTS, out_dir: Path = DEFAULT_OUT) -> dict[str, Path]:
    """Execute the full audit and write all v2 deliverables to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data, saved, sources = load_matched(root)
    drugs = sorted(data.drug.unique())

    with threadpool_limits(limits=1, user_api="blas"):
        total, by_fold, by_drug = paired_estimates(data, saved)

    cal_bins, cal_df, fold_cal = compute_calibration(data)
    overall_df, per_drug_df, per_fold_df, paired_df = build_metric_tables(
        total, by_fold, by_drug, saved, fold_cal, drugs
    )
    generate_plots(data, cal_bins, cal_df, fold_cal, overall_df, out_dir)

    report_text = _dynamic_report(
        data, overall_df, per_fold_df, paired_df, cal_df, cal_bins, fold_cal, sources
    )

    provenance = {
        "audit_seed": SEED,
        "bootstrap_draws": DRAWS,
        "matched_pairs": int(len(data)),
        "matched_isolates": int(data.id.nunique()),
        "antibiotics": drugs,
        "folds": list(FOLDS),
        "models": sources,
    }

    outputs = {
        "report": out_dir / "report.md",
        "overall_metrics": out_dir / "overall_metrics.csv",
        "per_antibiotic_metrics": out_dir / "per_antibiotic_metrics.csv",
        "per_fold_metrics": out_dir / "per_fold_metrics.csv",
        "paired_comparisons": out_dir / "paired_comparisons.csv",
        "calibration_metrics": out_dir / "calibration_metrics.csv",
        "calibration_bins": out_dir / "calibration_bins.csv",
        "experiment_provenance": out_dir / "experiment_provenance.json",
    }
    _atomic_write_text(outputs["report"], report_text)
    _atomic_write_text(outputs["overall_metrics"], overall_df.to_csv(index=False))
    _atomic_write_text(outputs["per_antibiotic_metrics"], per_drug_df.to_csv(index=False))
    _atomic_write_text(outputs["per_fold_metrics"], per_fold_df.to_csv(index=False))
    _atomic_write_text(outputs["paired_comparisons"], paired_df.to_csv(index=False))
    _atomic_write_text(outputs["calibration_metrics"], cal_df.to_csv(index=False))
    _atomic_write_text(outputs["calibration_bins"], cal_bins.to_csv(index=False))
    _atomic_write_text(outputs["experiment_provenance"], json.dumps(provenance, indent=2) + "\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=EXPERIMENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    outputs = run_audit(root=args.experiments_root, out_dir=args.out)
    for key, path in outputs.items():
        print(f"Wrote {key}: {path}")


if __name__ == "__main__":
    main()
