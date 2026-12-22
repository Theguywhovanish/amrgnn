"""Verify held-out pairs and report equal-drug averages for the complete run."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "experiments/matched_five_lab_10fold"


def main():
    frame = pd.read_csv(OUT / "fold_metrics.csv")
    keys = ["antibiotic", "fold", "model"]
    assert len(frame) == 900 and not frame.duplicated(keys).any()
    assert frame.antibiotic.nunique() == 18 and frame.model.nunique() == 5
    assert frame.groupby(["antibiotic", "model"]).fold.nunique().eq(10).all()
    for (drug, fold), group in frame.groupby(keys[:2]):
        expected = None
        for row in group.itertuples():
            path = OUT / f"fold_{fold:02d}" / drug / row.model
            p = pd.read_csv(path / "predictions.csv", dtype={"id": str})
            assert (path / "best.pt").is_file() and p.id.is_unique
            labels = p.set_index("id").label
            if expected is None:
                expected = labels
            pd.testing.assert_series_equal(expected, labels)
            assert np.isclose(roc_auc_score(labels, p.probability), row.auroc)
    columns = ["auroc", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"]
    by_drug = frame.groupby(["model", "antibiotic"])[columns].mean()
    overall = by_drug.groupby("model").mean()
    overall.to_csv(OUT / "overall.csv")
    print(overall.round(5).to_string())


if __name__ == "__main__":
    main()
