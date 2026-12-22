"""Isolate-cluster bootstrap of paired held-out model scores."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "experiments/m4_pretraining_controls"
MODELS = ["Scratch", "Target-only pretraining", "Shared M4"]
METRICS = ["auroc", "balanced_accuracy", "vme", "me"]


def scores(y, p, weights, *, metrics=METRICS):
    """Score each row of observation weights, grouping tied probabilities together."""
    order = np.argsort(p, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    y_sorted = y[order]
    w_sorted = weights[:, order]
    positive = np.add.reduceat(w_sorted * y_sorted, boundaries, axis=1)
    negative = np.add.reduceat(w_sorted * (1 - y_sorted), boundaries, axis=1)
    pos = positive.sum(axis=1)
    neg = negative.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (positive * (negative.cumsum(axis=1) - .5 * negative)).sum(axis=1) / (pos * neg)
        vme = weights @ ((y == 1) & (p <= .5)).astype(float) / pos
        me = weights @ ((y == 0) & (p > .5)).astype(float) / neg
    values = {"auroc": auc, "balanced_accuracy": 1 - .5 * (vme + me), "vme": vme, "me": me}
    if "resistant_f1" in metrics or "mcc" in metrics:
        pred_pos = (p > .5).astype(float)
        tp = weights @ ((y == 1) & (pred_pos == 1)).astype(float)
        fp = weights @ ((y == 0) & (pred_pos == 1)).astype(float)
        fn = weights @ ((y == 1) & (pred_pos == 0)).astype(float)
        tn = weights @ ((y == 0) & (pred_pos == 0)).astype(float)
        if "resistant_f1" in metrics:
            f1_denom = 2 * tp + fp + fn
            values["resistant_f1"] = np.divide(
                2 * tp, f1_denom, out=np.zeros_like(f1_denom, dtype=float), where=f1_denom > 0
            )
        if "mcc" in metrics:
            mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            values["mcc"] = np.divide(
                tp * tn - fp * fn, mcc_denom, out=np.zeros_like(mcc_denom, dtype=float), where=mcc_denom > 0
            )
    if "pr_auc_ap" in metrics:
        # Each distinct score contributes precision times the increase in recall.
        hits = positive[:, ::-1]
        retrieved = (hits + negative[:, ::-1]).cumsum(axis=1)
        precision = np.divide(
            hits.cumsum(axis=1), retrieved,
            out=np.zeros_like(retrieved, dtype=float), where=retrieved > 0,
        )
        with np.errstate(invalid="ignore"):
            values["pr_auc_ap"] = (precision * hits).sum(axis=1) / pos
    if "brier" in metrics:
        values["brier"] = (weights @ np.square(p - y)) / (pos + neg)
    return np.column_stack([values[name] for name in metrics])


def main():
    reference = pd.read_csv(ROOT / "fold_metrics.csv").set_index(["antibiotic", "fold", "model"])
    frames = {}
    for drug, fold in reference.index.droplevel("model").unique():
        frames[drug, fold] = pd.read_csv(
            ROOT / f"fold_{fold:02d}" / drug / "predictions.csv", dtype={"id": str},
        )
    drugs = sorted({drug for drug, _ in frames})
    assert len(drugs) == 18 and len(frames) == 180
    for drug in drugs:
        ids = pd.concat([frames[drug, fold].id for fold in range(1, 11)])
        assert ids.is_unique
    ids = sorted(set().union(*(set(frame.id) for frame in frames.values())))
    lookup = {ident: i for i, ident in enumerate(ids)}
    rng = np.random.default_rng(422)
    draws = 5000
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    weights = np.vstack([np.ones(len(ids), dtype=int), weights])
    paired = np.empty((len(drugs), 10, draws + 1, 2, len(METRICS)))
    for i, drug in enumerate(drugs):
        for fold in range(1, 11):
            frame = frames[drug, fold]
            y = frame.label.to_numpy()
            w = weights[:, frame.id.map(lookup).to_numpy()]
            values = []
            for model in MODELS:
                values.append(scores(y, frame[model].to_numpy(), w))
                expected = reference.loc[(drug, fold, model), METRICS].to_numpy(float)
                np.testing.assert_allclose(values[-1][0], expected, atol=1e-7)
            paired[i, fold - 1] = np.stack([values[2] - values[0], values[2] - values[1]], axis=1)

    # Keep the original equal-fold and equal-drug averaging. Draws without both
    # classes in a contributing fold are omitted for that statistic.
    by_drug = paired.mean(axis=1)
    rows = []
    for name, values in [("Overall", by_drug.mean(axis=0)), *zip(drugs, by_drug)]:
        for c, baseline in enumerate(MODELS[:2]):
            for j, metric in enumerate(METRICS):
                samples = values[1:, c, j]
                samples = samples[np.isfinite(samples)]
                lower, upper = np.quantile(samples, [.025, .975])
                rows.append(dict(antibiotic=name, baseline=baseline, metric=metric,
                                 delta=values[0, c, j], lower_95=lower, upper_95=upper,
                                 valid_draws=len(samples)))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "paired_isolate_bootstrap.csv", index=False)
    print(result[result.antibiotic == "Overall"].to_string(index=False))
    print(result[result.metric.eq("auroc") & result.baseline.eq(MODELS[1])]
          .sort_values("delta").to_string(index=False))


if __name__ == "__main__":
    main()
