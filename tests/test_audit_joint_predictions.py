"""Validation tests for joint prediction audit metrics, consistency guards, and reproducibility."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_m4_paired_predictions import scores  # noqa: E402
from audit_joint_predictions import (  # noqa: E402
    METRICS,
    RUNS,
    compute_calibration,
    load_matched,
    read_run,
    run_audit,
)


def _create_synthetic_run(
    root: Path,
    model: str,
    *,
    n_drugs: int = 18,
    n_folds: int = 10,
    seed: int = 10,
    include_manifest: bool = True,
) -> None:
    directory, pattern = RUNS[model]
    folder = root / directory
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 40 isolates (4 per fold) -> 40 * 18 = 720 pairs, both classes in every (fold, drug).
    isolates = [f"iso_{i:03d}" for i in range(n_folds * 4)]
    splits = pd.DataFrame({
        "id": isolates,
        "test_fold": [i // 4 + 1 for i in range(len(isolates))],
    })
    splits.to_csv(folder / "splits.csv", index=False)

    drugs = [f"Drug_{d:02d}" for d in range(n_drugs)]
    fold_rows = []
    model_col = "AMRHeteroSAGE (joint)" if model == "HeteroSAGE" else model

    for fold in range(1, n_folds + 1):
        fold_ids = splits.loc[splits.test_fold == fold, "id"].tolist()
        pred_rows = []
        for drug in drugs:
            for k, iso in enumerate(fold_ids):
                y = k % 2
                p = float(np.clip(0.2 + 0.6 * y + rng.normal(0, 0.05), 0.01, 0.99))
                pred_rows.append({"id": iso, "drug": drug, "label": y, "probability": p})

            sub = [r for r in pred_rows if r["drug"] == drug]
            ys = np.array([r["label"] for r in sub])
            ps = np.array([r["probability"] for r in sub])
            est = scores(
                ys,
                ps,
                np.ones((1, len(ys))),
                metrics=("auroc", "pr_auc_ap", "balanced_accuracy", "resistant_f1", "mcc", "vme", "me"),
            )[0]
            fold_rows.append({
                "fold": fold,
                "antibiotic" if model == "HeteroSAGE" else "drug": drug,
                "model": model_col,
                "best_epoch": 5,
                "auroc": est[0],
                "pr_auc_ap": est[1],
                "balanced_accuracy": est[2],
                "resistant_f1": est[3],
                "mcc": est[4],
                "vme": est[5],
                "me": est[6],
                "test_n": len(ys),
            })
        pd.DataFrame(pred_rows).to_csv(folder / pattern.format(fold), index=False)

    pd.DataFrame(fold_rows).to_csv(folder / "folds.csv", index=False)
    if include_manifest and model == "HeteroSAGE":
        (folder / "manifest.json").write_text(
            json.dumps({"mode": "joint", "status": "complete", "split_seed": 422}),
            encoding="utf-8",
        )


class AuditJointPredictionsTests(unittest.TestCase):
    def test_scores_match_sklearn_with_ties_exact_half_and_weights(self) -> None:
        rng = np.random.default_rng(123)
        y = rng.integers(0, 2, size=80)
        # Include repeated/tied probabilities and exact 0.5 boundary (must classify as negative since p > 0.5).
        p = rng.choice([0.1, 0.35, 0.5, 0.500001, 0.75, 0.9], size=80)
        w = rng.exponential(size=(4, 80))
        w[0] = 1.0

        computed = scores(y, p, w, metrics=METRICS)
        pred = (p > 0.5).astype(int)

        for row_idx in range(w.shape[0]):
            sw = w[row_idx]
            expected = [
                roc_auc_score(y, p, sample_weight=sw),
                average_precision_score(y, p, sample_weight=sw),
                balanced_accuracy_score(y, pred, sample_weight=sw),
                f1_score(y, pred, sample_weight=sw, zero_division=0),
                matthews_corrcoef(y, pred, sample_weight=sw),
                1.0 - (sw[(y == 1) & (pred == 1)].sum() / sw[y == 1].sum()),
                1.0 - (sw[(y == 0) & (pred == 0)].sum() / sw[y == 0].sum()),
                brier_score_loss(y, p, sample_weight=sw),
            ]
            np.testing.assert_allclose(computed[row_idx], expected, rtol=0, atol=1e-10)

    def test_consistency_rejects_duplicates_missing_folds_mismatches_and_invalid_probs(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            for idx, model in enumerate(RUNS):
                _create_synthetic_run(base, model, seed=10 + idx)

            matched, _, _ = load_matched(base)
            self.assertEqual(len(matched), 720)

        # 1. Duplicate (id, drug) pair.
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            _create_synthetic_run(base, "M4")
            p1 = base / RUNS["M4"][0] / RUNS["M4"][1].format(1)
            df = pd.read_csv(p1, dtype={"id": str})
            pd.concat([df, df.iloc[:1]], ignore_index=True).to_csv(p1, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_run(base, "M4")

        # 2. Missing fold prediction file.
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            _create_synthetic_run(base, "M4")
            (base / RUNS["M4"][0] / RUNS["M4"][1].format(10)).unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                read_run(base, "M4")

        # 3. Invalid probability (> 1.0).
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            _create_synthetic_run(base, "M4")
            p1 = base / RUNS["M4"][0] / RUNS["M4"][1].format(1)
            df = pd.read_csv(p1, dtype={"id": str})
            df.loc[0, "probability"] = 1.25
            df.to_csv(p1, index=False)
            with self.assertRaisesRegex(ValueError, "invalid probabilities"):
                read_run(base, "M4")

        # 4. Mismatched labels between M4 and M5.
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            for idx, model in enumerate(RUNS):
                _create_synthetic_run(base, model, seed=10 + idx)
            p1 = base / RUNS["M5"][0] / RUNS["M5"][1].format(1)
            df = pd.read_csv(p1, dtype={"id": str})
            df.loc[0, "label"] = 1 - int(df.loc[0, "label"])
            df.to_csv(p1, index=False)
            with self.assertRaisesRegex(ValueError, "differ from M4"):
                load_matched(base)

    def test_all_positive_and_all_negative_fold_flags_and_calibration(self) -> None:
        df = pd.DataFrame({
            "fold": [1, 1, 2, 2, 3, 3],
            "drug": ["D1"] * 6,
            "id": ["a", "b", "c", "d", "e", "f"],
            "label": [0, 1, 0, 1, 0, 1],
            "M4": [0.1, 0.9, 0.2, 0.8, 0.1, 0.9],
            "M5": [0.2, 0.8, 0.51, 0.7, 0.3, 0.7],  # Fold 2 all > 0.5 -> all_positive
            "HeteroSAGE": [0.2, 0.8, 0.3, 0.5, 0.2, 0.8],  # Fold 2 exact 0.5 -> all_negative
        })
        cal_bins, cal_df, fold_flags = compute_calibration(df)
        self.assertFalse(cal_bins.empty)
        self.assertIn("mce", cal_df.columns)
        self.assertEqual(set(cal_df.scope), {"pooled", "macro_fold"})

        f2_m5 = fold_flags[(fold_flags.model == "M5") & (fold_flags.fold == 2)].iloc[0]
        self.assertTrue(bool(f2_m5.single_class_flag))
        self.assertEqual(f2_m5.single_class_type, "all_positive")

        f2_hs = fold_flags[(fold_flags.model == "HeteroSAGE") & (fold_flags.fold == 2)].iloc[0]
        self.assertTrue(bool(f2_hs.single_class_flag))
        self.assertEqual(f2_hs.single_class_type, "all_negative")

    def test_dynamic_report_with_healthy_fold9_and_missing_metadata(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            base = Path(tmp_dir)
            exp_root = base / "exp"
            out_dir = base / "out"
            for idx, model in enumerate(RUNS):
                _create_synthetic_run(exp_root, model, seed=20 + idx, include_manifest=False)

            outputs = run_audit(root=exp_root, out_dir=out_dir)
            report_text = outputs["report"].read_text(encoding="utf-8")
            self.assertIn("Single-class prediction folds at `p > 0.5`: none.", report_text)
            self.assertNotIn("SINGLE_CLASS", report_text)
            self.assertIn("all 720 pairs", report_text)
            self.assertIn("was epoch 5.", report_text)
            self.assertNotIn("higher pooled calibration error", report_text)
            prov = json.loads(outputs["experiment_provenance"].read_text(encoding="utf-8"))
            self.assertEqual(prov["models"]["HeteroSAGE"]["split_seed"], "unknown")
            for png in ("reliability_diagram.png", "probability_distribution.png", "fold_comparison.png", "metric_comparison.png"):
                self.assertTrue((out_dir / png).is_file())

    def test_deterministic_audit_on_saved_experiments(self) -> None:
        exp_dir = ROOT / "experiments"
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            tmp = Path(tmp_dir)
            out1 = run_audit(root=exp_dir, out_dir=tmp / "run1")
            out2 = run_audit(root=exp_dir, out_dir=tmp / "run2")
            for key in ("report", "overall_metrics", "per_antibiotic_metrics", "per_fold_metrics", "paired_comparisons", "calibration_metrics", "calibration_bins", "experiment_provenance"):
                self.assertEqual(out1[key].read_text(encoding="utf-8"), out2[key].read_text(encoding="utf-8"), f"Non-deterministic output: {key}")


if __name__ == "__main__":
    unittest.main()
