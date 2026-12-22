"""Compare fixed and validation-selected thresholds on the known-drug M4 folds."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import run_m4_joint_id as joint

OUT = joint.base.EXP / "m4_validation_thresholds"
REFERENCE = joint.base.EXP / "m4_joint_id_10fold_rerun"
METRICS = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]


def choose_threshold(labels, probabilities):
    false_positive, true_positive, thresholds = roc_curve(
        labels, probabilities, drop_intermediate=False,
    )
    # roc_curve uses >=. Move each boundary one float64 step to match metrics' >.
    thresholds = np.nextafter(thresholds.astype(np.float64), -np.inf)
    best = np.isclose(true_positive - false_positive,
                      (true_positive - false_positive).max(), rtol=0, atol=1e-12)
    candidates = thresholds[best]
    return candidates[np.argmin(abs(candidates - .5))]


def main():
    joint.main(out=OUT, variants=((True, "M4"),), reference=REFERENCE, save_validation=True)
    splits = pd.read_csv(OUT / "splits.csv", dtype={"id": str}).set_index("id").test_fold
    rows = []
    for fold in range(1, 11):
        valid = pd.read_csv(OUT / f"fold_{fold:02d}_M4_validation.csv", dtype={"id": str})
        test = pd.read_csv(OUT / f"fold_{fold:02d}_M4_predictions.csv", dtype={"id": str})
        prior = pd.read_csv(REFERENCE / f"fold_{fold:02d}_M4_predictions.csv", dtype={"id": str})
        pd.testing.assert_frame_equal(test[["id", "drug", "label"]], prior[["id", "drug", "label"]])
        assert splits.loc[test.id].eq(fold).all()
        assert splits.loc[valid.id].eq(fold % 10 + 1).all()
        for drug, scored in test.groupby("drug"):
            tuning = valid[valid.drug == drug]
            threshold = choose_threshold(tuning.label, tuning.probability)
            for model, cutoff in (("Fixed 0.5", .5), ("Validation threshold", threshold)):
                scores = joint.base.metrics(scored.label.to_numpy(), scored.probability.to_numpy(),
                                            threshold=cutoff)
                rows.append(dict(drug=drug, fold=fold, model=model, threshold=cutoff,
                                 vme=1-scores["resistant_recall"], me=1-scores["specificity"], **scores))
    frame = pd.DataFrame(rows)
    assert len(frame) == 360 and not frame.duplicated(["drug", "fold", "model"]).any()
    frame.to_csv(OUT / "threshold_folds.csv", index=False)
    summary = frame.groupby(["drug", "model"])[METRICS].mean()
    summary.to_csv(OUT / "threshold_summary.csv")
    overall = summary.groupby("model").mean()
    overall.to_csv(OUT / "threshold_overall.csv")
    print(overall.to_string(), flush=True)


if __name__ == "__main__":
    main()
