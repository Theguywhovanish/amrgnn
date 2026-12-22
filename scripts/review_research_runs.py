"""Read-only audit of the archived 18-drug study. No model imports or inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

if __package__:
    from .model_names import LEGACY as LEGACY_NAMES, named_table
else:
    from model_names import LEGACY as LEGACY_NAMES, named_table

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ("laboratory_10fold_three_models", "bvbrc_rs_audit_2026-10-28/candidate_labels", "bvbrc"),
    ("laboratory_10fold_remaining_patric_10", "patric_remaining_labels_2026-11-13", "patric"),
]
LEGACY = {"Baseline GNN": "baseline_gnn", "Without STRING": "without_STRING",
          "Fully combined": "fully_combined"}
# Protocol, archive, fold table, format of the prediction files.
TWO_STAGE = {
    "m5_two_stage": "M5 (two-stage)",
    "amr_hetero_sage_two_stage": "AMRHeteroSAGE (two-stage)",
    "gine_sage_skip_two_stage": "20c_GINE_Skip (two-stage)",
    "amr_model_c_two_stage": "AMRModelC (two-stage)",
}
RUNS = [
    ("drug", "matched_five_lab_10fold", "fold_metrics", "nested"),
    ("drug", "matched_three_lab_10fold_rerun", "fold_metrics", "nested"),
    ("drug", "m2_width_pilot", "folds", "summary"),
    ("drug", "m3_gated_fusion", "folds", "summary"),
    ("drug", "m4_transfer_original_folds", "fold_metrics", "named"),
    ("drug", "m4_drug_gates_selected_unitigs", "fold_metrics", "wide"),
    ("drug", "m4_pretraining_controls", "fold_metrics", "wide_val"),
    ("drug", "shared_m4_modalities", "fold_metrics", "wide_val"),
    ("drug", "amr_drug_film", "fold_metrics", "wide_val"),
    ("drug", "amr_drug_cross_attn", "fold_metrics", "wide_val"),
    *(("drug", run, "fold_metrics", "wide_val") for run in TWO_STAGE),
    ("common_transfer", "m4_transfer_10fold", "fold_metrics", "nested"),
    ("joint", "m4_joint_id", "folds", "joint"),
    ("joint", "m4_joint_id_10fold_rerun", "folds", "joint"),
    ("joint", "m5_joint_smiles_10fold_rerun", "folds", "joint"),
    ("joint", "m4_drug_gates", "folds", "joint"),
    ("joint", "amr_drug_cross_attn", "folds", "task"),
    ("joint", "amr_hetero_sage", "folds", "task"),
    ("joint", "amr_model_c", "folds", "task"),
]
METRICS = ["auroc", "pr_auc_ap", "balanced_accuracy", "mcc", "brier"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_rows(file, sep=","):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=sep))


def unique(rows, key, value, source):
    require(all(float(r[value]).is_integer() for r in rows), f"Non-integer {value} in {source}")
    result = {r[key]: int(float(r[value])) for r in rows}
    require(len(result) == len(rows), f"Duplicate ID in {source}")
    return result


def load_plans(exp):
    labels, plans, folders = {}, {}, {}
    for run, lab, suffix in SOURCES:
        root = exp / run / "selection"
        for directory in sorted((root / "split_01").iterdir()):
            if not directory.is_dir():
                continue
            drug = directory.name
            require(drug not in labels, f"Duplicate drug {drug}")
            file = exp / lab / f"labels_{drug}_{suffix}_laboratory.csv"
            y = unique(read_rows(file), "id", drug, file)
            labels[drug] = y
            seen = []
            for fold in range(1, 11):
                path = root / f"split_{fold:02d}" / drug
                plan = json.loads((path / "split.json").read_text())
                ids = plan["train"] + plan["validation"] + plan["test"]
                require(len(ids) == len(set(ids)) and set(ids) == set(y), f"Bad split {path}")
                for part in ("train", "validation", "test"):
                    require({y[i] for i in plan[part]} == {0, 1}, f"Bad labels {path} {part}")
                pheno = unique(read_rows(path / "training.pheno", "\t"), "samples", "phenotype", path)
                require(pheno == {i: y[i] for i in plan["train"]}, f"Selection labels {path}")
                folder = exp / run / "models" / f"fold_{fold:02d}" / drug
                saved = json.loads((folder / "inputs.json").read_text())
                require(saved["split"] == plan, f"Fit split {path}")
                digest = hashlib.sha256((path / "selected_unitigs.tsv").read_bytes()).hexdigest()
                require(digest == saved["selected_sha256"], f"Selection digest {path}")
                seen.extend(plan["test"])
                folders[drug, fold] = folder
                plans[drug, fold] = plan
            require(sorted(seen) == sorted(y), f"Repeated or absent OOF IDs for {drug}")
    require(len(labels) == 18, "Incomplete study")
    return labels, plans, folders


def check_rows(rows, ids, labels, columns, path, legacy=False):
    key, lab = ("isolate_id", "laboratory_label") if legacy else ("id", "label")
    y = unique(rows, key, lab, path)
    require(y == {i: labels[i] for i in ids}, f"ID/label mismatch {path}")
    p = np.asarray([[float(row[c]) for row in rows] for c in columns])
    require(((p >= 0) & (p <= 1)).all(), f"Invalid probabilities {path}")
    return np.array(list(y.values())), p


def score(y, p):
    z = p > .5
    pos = y == 1
    tp, fp = float(sum(z & pos)), float(sum(z & ~pos))
    fn, tn = float(sum(~z & pos)), float(sum(~z & ~pos))
    den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(auroc=roc_auc_score(y, p), pr_auc_ap=average_precision_score(y, p),
                balanced_accuracy=.5*(tp/(tp+fn) + tn/(tn+fp)),
                mcc=(tp*tn-fp*fn)/den if den else 0., brier=np.mean((p-y)**2))


def legacy_histories(folders, out):
    rows = []
    for (drug, fold), directory in folders.items():
        for name, subdir in LEGACY.items():
            d = directory / subdir
            path = d / ("history.json" if name == "Baseline GNN" else "combined_amr_virulence_history.json")
            series = json.loads(path.read_text())
            summary = json.loads((d / "training_summary.json").read_text())
            require(len(series) == summary["epochs"], f"Wrong history length {path}")
            for epoch, row in enumerate(series, 1):
                require(row["epoch"] == epoch, f"Skipped epoch {path}")
                val = row.get("validation_loss", row.get("validation_weighted_logloss"))
                require(np.isfinite([row["train_loss"], val]).all(), f"Invalid losses {path}")
                rows.append((name, drug, fold, epoch, row["train_loss"], val, summary["best_epoch"]))
    df = pd.DataFrame(rows, columns=["model", "drug", "fold", "epoch", "train_loss", "val_loss", "best_epoch"])
    named_table(df, strict=True).to_csv(out / "historical_epochs.csv", index=False)
    from matplotlib.figure import Figure
    fig = Figure(figsize=(13, 5.1), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, name in zip(axes, LEGACY):
        title = LEGACY_NAMES[name].replace(" + ", "\n+ ", 1)
        data = df[df.model == name]
        groups = data.groupby("epoch")
        # Truncate the tail once fewer than half the runs remain.
        n = groups.size()
        x = n[n >= n.max()/2].index
        for col, label, color in [("train_loss", "Training", "#166881"), ("val_loss", "Validation", "#bf5120")]:
            q = groups[col].quantile([.25, .5, .75]).unstack().loc[x]
            ax.plot(x, q[.5], color=color, label=label, linewidth=2)
            ax.fill_between(x, q[.25], q[.75], color=color, alpha=.14)
        ax.set(title=title, xlabel=f"Epoch     ({n.iloc[0]} to {n.loc[x[-1]]} runs)", ylabel="Loss")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("Laboratory runs by antibiotic and fold  |  Median and middle 50% of active runs", fontsize=14)
    fig.supxlabel("Each panel uses its own loss scale. Curves stop when fewer than half the fits remain.", fontsize=10)
    fig.savefig(out / "historical_curves.png", dpi=155)
    return len(df)


def paired_results(folds, out):
    if "model_id" in folds:
        folds = folds.assign(model=folds.model_id)
    matched = "matched_five_lab_10fold"
    plain = "AMRGNN+AMRFinder"
    controls = "m4_pretraining_controls"
    rerun = "m4_joint_id_10fold_rerun"
    bench = "structure_benchmark"
    pairs = [
        (matched, plain, matched, "AMRGNN"),
        (matched, plain + "+ESM2", matched, plain),
        (matched, plain + "+SMILES", matched, plain),
        (matched, plain + "+ESM2+SMILES", matched, plain),
        ("m2_width_pilot", "M2", "m2_width_pilot", "M1"),
        ("m3_gated_fusion", "M3", "m2_width_pilot", "M2"),
        ("m4_joint_id", "M4", "m4_joint_id", "Joint M3"),
        ("m4_drug_gates", "M4 + drug gates", "m4_drug_gates", "M4"),
        ("m5_joint_smiles_10fold_rerun", "M5", rerun, "M4"),
        ("amr_drug_cross_attn", "AMRDrugCrossAttn (joint)", rerun, "M4"),
        ("amr_model_c", "AMRModelC (joint)", "amr_drug_cross_attn", "AMRDrugCrossAttn (joint)"),
        (bench, "20a_CrossAttn", bench, "20a_GINE"),
        (bench, "20c_GINE_Skip", bench, "20a_GINE"),
        (controls, "Shared M4", controls, "Scratch"),
        (controls, "Shared M4", controls, "Target-only pretraining"),
        (controls, "Shared gated M4", controls, "Shared M4"),
        ("amr_drug_film", "AMRDrugFiLM", controls, "Shared M4"),
        ("amr_drug_cross_attn", "AMRDrugCrossAttn", controls, "Shared M4"),
        ("amr_drug_cross_attn", "AMRDrugCrossAttn", "amr_drug_film", "AMRDrugFiLM"),
    ]
    pairs.extend((run, name, controls, "Shared M4") for run, name in TWO_STAGE.items())
    groups = {(r, m): g.set_index("fold") for (r, m), g in folds.groupby(["run", "model"])}
    rows = []
    for run, name, reference, baseline in pairs:
        a, b = groups[run, name], groups[reference, baseline]
        require(a.protocol.equals(b.protocol) and len(a) == 10, "Unpaired folds")
        diff = a[METRICS] - b[METRICS]
        row = dict(protocol=a.protocol.iloc[0], run=run, model=name, reference=reference,
                   baseline=baseline, auroc_wins=int((diff.auroc > 1e-10).sum()),
                   auroc_ties=int((diff.auroc.abs() <= 1e-10).sum()))
        for col in METRICS:
            row[col + "_delta"] = diff[col].mean()
            row[col + "_delta_sd"] = diff[col].std()
        rows.append(row)
    named_table(pd.DataFrame(rows), strict=True).to_csv(out / "paired_deltas.csv", index=False)


def check_legacy_ids(directory, out):
    """Describe old repeated holdouts separately from the laboratory folds."""
    groups = {}
    for train in sorted(directory.rglob("*_train.ids")):
        name = train.name.removesuffix("_train.ids")
        if name.startswith("._"):
            continue
        paths = {role: train.with_name(f"{name}_{role}.ids")
                 for role in ("train", "val", "predict", "whole")}
        parts = {role: path.read_text(encoding="utf-8-sig").splitlines()
                 for role, path in paths.items() if path.exists()}
        full = parts["train"] + parts["val"] + parts["predict"]
        require(len(full) == len(set(full)), f"Overlap in {train}")
        if "whole" in parts:
            require(sorted(parts["whole"]) == sorted(full), f"Coverage in {train}")
        family = "numbered" if train.parent.name.isdigit() else "standalone"
        groups.setdefault((family, name), []).append(parts["predict"])
    rows = []
    for (family, name), tests in groups.items():
        ids = [ident for test in tests for ident in test]
        rows.append(dict(family=family, drug=name, splits=len(tests), test_rows=len(ids),
                         unique_test_ids=len(set(ids)), repeat_rows=len(ids) - len(set(ids))))
    if rows:
        pd.DataFrame(rows).to_csv(out / "legacy_splits.csv", index=False)


def audit(exp, out):
    labels, plans, folders = load_plans(exp)
    out.mkdir(exist_ok=True, parents=True)
    check_legacy_ids(exp.parent / "data/splits", out)
    epochs = legacy_histories(folders, out)
    print(f"{len(plans)} laboratory splits, {epochs} archived epoch records", flush=True)
    common = unique(read_rows(exp / "m4_joint_id_10fold_rerun/splits.csv"), "id", "test_fold", "M4")
    require(set(common) == set().union(*labels.values()) and set(common.values()) == set(range(1, 11)),
            "Invalid common folds")
    for run in {r for kind, r, *_ in RUNS if kind != "drug"} | {"structure_benchmark"}:
        require(common == unique(read_rows(exp/run/"splits.csv"), "id", "test_fold", run), f"Splits {run}")
    tables, checks = [], []
    for protocol, run, file, style in [("drug", "laboratory", "", "legacy"), *RUNS]:
        root = exp / run
        if style == "legacy":
            df = pd.concat([pd.read_csv(exp/r/"fold_metrics.csv") for r, *_ in SOURCES])
        else:
            df = pd.read_csv(root / (file + ".csv"))
        df = df.rename(columns={"antibiotic": "drug"}).set_index(["drug", "fold", "model"]).sort_index()
        require(df.index.is_unique, f"Duplicate fold row in {run}")
        names = sorted(df.index.get_level_values("model").unique())
        reported = [metric for metric in METRICS if metric in df]
        require(np.isfinite(df[reported].to_numpy()).all(), f"Invalid metric in {run}")
        if style == "legacy":
            alias = pd.read_csv(exp/"baseline_amrfinder_all18_10fold.csv").replace(
                {"model": {"Genomic GNN + AMRFinder": "Without STRING"}})
            alias = alias.rename(columns={"antibiotic": "drug"}).set_index(["drug", "fold", "model"])
            require(len(alias) == 360 and alias.index.is_unique and
                    np.allclose(df.loc[alias.index, reported], alias[reported], atol=1e-10, rtol=0),
                    "Legacy result aliases have changed")
        expected = {(d, f, n) for d, f in plans for n in names}
        require(set(df.index) == expected and len(names), f"Incomplete table {run}")
        counts = {n: [0, 0] for n in names}
        mismatch = {n: {m: 0 for m in METRICS} for n in names}
        for fold in range(1, 11):
            cached = {}
            if style in {"joint", "task"}:
                for name in names:
                    path = root / (f"fold_{fold:02d}_{name.replace(' ', '_')}_predictions.csv"
                                   if style == "joint" else f"task_{fold:02d}_predictions.csv")
                    buckets = {d: [] for d in labels}
                    for row in read_rows(path):
                        buckets[row["drug"]].append(row)
                    cached[name] = buckets
            for drug, y in labels.items():
                plan = plans[drug, fold]
                test = plan["test"] if protocol == "drug" else [i for i in y if common[i] == fold]
                directory = root / f"fold_{fold:02d}" / drug
                if "test_n" in df:
                    require(all(df.at[(drug, fold, n), "test_n"] == len(test) for n in names),
                            f"Wrong test count {run} {drug} {fold}")
                if style == "summary":
                    continue
                if style.startswith("wide"):
                    path = directory / "predictions.csv"
                    yt, preds = check_rows(read_rows(path), test, y, names, path)
                    if style == "wide_val":
                        path = directory / "validation.csv"
                        check_rows(read_rows(path), plan["validation"], y, names, path)
                for ix, name in enumerate(names):
                    if style.startswith("wide"):
                        p = preds[ix]
                    else:
                        if style == "legacy":
                            path = folders[drug, fold] / LEGACY[name] / "test_predictions.csv"
                        elif style == "named":
                            path = directory / f"{name}_predictions.csv"
                        elif style == "nested":
                            path = directory / name / "predictions.csv"
                        rows = cached[name][drug] if cached else read_rows(path)
                        yt, (p,) = check_rows(rows, test, y, ["probability"], path, style == "legacy")
                    counts[name][0] += len(test)
                    counts[name][1] += len(plan["validation"]) if style == "wide_val" else 0
                    key = (drug, fold, name)
                    computed = score(yt, p)
                    for metric, val in computed.items():
                        if metric in reported and abs(df.at[key, metric] - val) > 1e-6:
                            mismatch[name][metric] += 1
                    df.at[key, "brier"] = computed["brier"]
        for name in names:
            checks.append(dict(protocol=protocol, run=run, model=name, test_pairs=counts[name][0],
                               val_pairs=counts[name][1],
                               **{m + "_mismatches": mismatch[name][m] if counts[name][0] and m in reported
                                  else None for m in METRICS}))
        tables.append(df.reset_index().assign(run=run, protocol=protocol))
        print(protocol, run, len(df), flush=True)

    all_rows = pd.concat(tables, ignore_index=True)
    checkpoints = all_rows.loc[all_rows.run.isin(TWO_STAGE),
                               ["run", "model", "fold", "drug", "stage1_updates", "best_epoch"]].copy()
    for col in ("stage1_updates", "best_epoch"):
        require(((checkpoints[col] > 0) & (checkpoints[col] % 1 == 0)).all(), f"Invalid {col}")
        checkpoints[col] = checkpoints[col].astype(int)
    named_table(checkpoints, strict=True).to_csv(out/"two_stage_checkpoints.csv", index=False)
    keys = ["protocol", "run", "model", "fold"]
    folds = all_rows.groupby(keys)[METRICS].mean().reset_index()
    benchmark = pd.read_csv(exp/"structure_benchmark/joint_fold_summary.csv").rename(
        columns={"bacc_0.5": "balanced_accuracy"})
    require(len(benchmark) == 40 and all(sorted(g.fold) == list(range(1, 11))
            for _, g in benchmark.groupby("model")), "Incomplete benchmark")
    folds = pd.concat([folds, benchmark.assign(protocol="joint", run="structure_benchmark")], ignore_index=True)
    paired_results(folds, out)
    named_table(folds[keys + METRICS], strict=True).to_csv(out/"folds.csv", index=False)
    summary = folds.groupby(keys[:-1])[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = named_table(summary.reset_index(), strict=True)
    summary.to_csv(out/"model_summary.csv", index=False)
    named_table(pd.DataFrame(checks), strict=True).to_csv(out/"prediction_checks.csv", index=False)
    catalog = [summary]
    for mode in ("lodo", "loco"):
        table = pd.read_csv(exp / "structure_benchmark" / f"{mode}_per_drug.csv")
        require(not table.duplicated(["model", "antibiotic"]).any() and
                all(set(g.antibiotic) == set(labels) for _, g in table.groupby("model")), mode)
        averaged = table.groupby("model")[["auroc", "pr_auc_ap", "brier", "bacc_0.5"]].mean()
        cold = named_table(averaged.reset_index(), stage=mode, strict=True)
        cold.to_csv(out/f"{mode}.csv", index=False)
        catalog.append(cold.assign(protocol=mode, run="structure_benchmark"))
    ids = ["protocol", "run", "model_id", "model"]
    pd.concat([df[ids] for df in catalog], ignore_index=True).to_csv(out/"model_names.csv", index=False)
    print(f"{len(common)} isolates, {sum(map(len, labels.values()))} pairs. Metric discrepancies over 1e-6")
    mismatches = pd.DataFrame(checks).filter(like="_mismatches").sum()
    print(mismatches)
    require(not mismatches.any(), "Archived metrics disagree with predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT/"experiments")
    parser.add_argument("--out", type=Path, default=ROOT/"docs/research_review")
    args = parser.parse_args()
    audit(args.experiments, args.out)
