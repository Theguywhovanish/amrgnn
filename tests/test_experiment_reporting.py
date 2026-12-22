"""Regression tests for passive epoch reporting and archive integrity checks."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.experiment_history import History, plot_history
from scripts.experiment_outputs import run_output, run_status, task_indices
from scripts.review_research_runs import check_rows, score
from scripts import run_m4_joint_id, run_matched_five


def read_history(history):
    with history.path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ReportingTests(unittest.TestCase):
    def test_two_stage_history_files(self):
        with TemporaryDirectory() as folder:
            for stage in ("stage1", "stage2"):
                h = History(folder, "M5 (two-stage)", 2, "Example", stage, layout="standard")
                h.record(1, .6, **({"val_loss": .5, "best_epoch": 1} if stage == "stage2" else {}))
                h.record(2, .4, **({"val_loss": .7, "best_epoch": 1} if stage == "stage2" else {}))
                h.finish()
                self.assertEqual(h.path, Path(folder)/"history"/"fold_02"/"Example"/f"{stage}_history.csv")
                rows = read_history(h)
                self.assertEqual([r["stopping_epoch"] for r in rows], ["2", "2"])
                self.assertEqual(rows[-1]["best_epoch_so_far"], "1" if stage == "stage2" else "")
                self.assertGreater(plot_history(h.path).stat().st_size, 1000)

    def test_history_is_aggregate_only_and_handles_restarts(self):
        with TemporaryDirectory() as folder:
            h = History(folder, "example", 1, "A/B")
            h.record(1, .9, updates=3, y=[0, 1], probability=[.25, .75], val_loss=.6,
                     best_epoch=1, macro_auroc=.84)
            h.record(2, .8, updates=3, y=[1], probability=[.75], val_loss=.7, best_epoch=1)
            rows = read_history(h)
            self.assertEqual(rows[1]["updates"], "6")
            self.assertEqual(rows[1]["best_epoch_so_far"], "1")
            self.assertEqual(rows[1]["val_auroc"], "")
            self.assertEqual(rows[0]["val_auroc"], "1.0")
            self.assertEqual(rows[0]["val_ap"], "1.0")
            self.assertEqual(rows[0]["val_macro_auroc"], "0.84")
            self.assertAlmostEqual(float(rows[0]["val_brier"]), .0625)
            self.assertAlmostEqual(float(rows[0]["val_log_loss"]), -np.log(.75))
            self.assertFalse(any("test" in k for k in rows[0]))
            self.assertGreater(plot_history(h.path).stat().st_size, 1000)
            new = History(folder, "example", 1, "A/B")
            new.record(1, .5)
            self.assertNotEqual(new.path, h.path)
            self.assertEqual(len(read_history(h)), 2)
            self.assertEqual(read_history(new)[0]["val_n"], "")
            with self.assertRaises(ValueError):
                new.record(3, 1.)
            with self.assertRaises(ValueError):
                new.record(2, 1., y=[0], probability=[np.nan])

    def test_separate_modes_and_partial_status(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "amr_drug_cross_attn"
            args = SimpleNamespace(output=None, folds=None, drugs=None, smoke=False, mode="joint")
            self.assertEqual(run_output(args, root), root / "joint")
            args.mode = "two_stage"
            self.assertEqual(run_output(args, root), root / "two_stage")
            args.folds = [1]
            self.assertNotEqual(run_output(args, root), root / "two_stage")
            root.mkdir()
            (root / "manifest.json").write_text(json.dumps({"mode": "joint", "status": "complete"}))
            args.output = root
            with self.assertRaises(ValueError):
                run_output(args, root)
            self.assertEqual(run_status(False, 2, 10), "partial")
            self.assertEqual(run_status(False, 10, 10), "complete")
            self.assertEqual(task_indices(10, [1, 9], False), [0, 8])
            for invalid in ([0], [11], [2, 2]):
                with self.assertRaises(ValueError):
                    task_indices(10, invalid, False)

    def test_archive_checks_reject_duplicates_and_mismatches(self):
        rows = [{"id": "a", "label": "0", "p": "0.5"}, {"id": "b", "label": "1", "p": "0.75"}]
        args = (["a", "b"], {"a": 0, "b": 1}, ["p"], "sample")
        y, (prob,) = check_rows(rows, *args)
        self.assertEqual(score(y, prob)["balanced_accuracy"], 1.)
        for invalid in [rows + rows[:1], rows[:1], [rows[0], dict(rows[1], label="0")],
                        [rows[0], dict(rows[1], p="inf")]]:
            with self.assertRaises(ValueError):
                check_rows(invalid, *args)

    def test_passive_logging_preserves_existing_fit_outputs(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.tensor(0.0))

            def forward(self, x, *args):
                n = len(args[0]) if len(args) > 1 else len(x)
                return self.offset.expand(n)

        y = torch.tensor([0., 1.] * 3)
        parts = [np.arange(i, i + 2) for i in (0, 2, 4)]
        nodes = torch.arange(6)
        joint_args = (None, nodes, torch.zeros_like(nodes), y, parts, False, 1)
        with TemporaryDirectory() as folder:
            for fn, args in [(run_matched_five.fit, (y, None, y, parts)),
                             (run_m4_joint_id.fit, joint_args)]:
                h = History(folder, fn.__module__, 1)
                ref = fn(Constant(), *args)
                obs = fn(Constant(), *args, history=h)
                np.testing.assert_array_equal(ref[0], obs[0])
                self.assertEqual(ref[1], obs[1])
                data = read_history(h)
                self.assertEqual(len(data), 16)
                self.assertEqual(data[-1]["best_epoch_so_far"], "1")
                self.assertEqual(data[-1]["val_n"], "2")
            h = History(folder, "warmup", 1)
            run_m4_joint_id.fit(Constant(), *joint_args, fixed_updates=2, history=h)
            self.assertEqual([row["val_loss"] for row in read_history(h)], ["", ""])


if __name__ == "__main__":
    unittest.main()
