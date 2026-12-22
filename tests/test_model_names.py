"""Public names change independently of archived keys and metric values."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.experiment_history import History
from scripts.model_names import model_name, named_table, save_named_summary


class ModelNameTests(unittest.TestCase):
    def test_context_resolves_reused_ids(self):
        self.assertIn("drug ID [joint]", model_name("M4", "m4_joint_id"))
        self.assertIn("two-stage", model_name("M4", "m4_drug_gates_selected_unitigs"))
        self.assertIn("SMILES CNN", model_name("M5"))
        self.assertIn("GraphSAGE", model_name("AMRModelC (joint)"))
        self.assertNotIn("GraphSAGE", model_name("20a_GINE"))
        self.assertIn("held-out class", model_name("20a_ID", stage="loco"))
        self.assertIn("ID at evaluation", model_name("20a_FiLM_GINE", stage="joint"))
        self.assertNotIn("ID at evaluation", model_name("20a_FiLM_GINE", stage="lodo"))
        self.assertEqual(model_name("custom"), "custom")
        with self.assertRaises(ValueError):
            model_name("custom", strict=True)

    def test_comparison_uses_reference_run_without_mutating_source(self):
        source = pd.DataFrame([dict(model="M4", run="m4_joint_id", baseline="M4",
                                    reference="m4_drug_gates_selected_unitigs", auroc_delta=.015)])
        result = named_table(source, strict=True)
        self.assertEqual(source.model.iloc[0], "M4")
        self.assertNotEqual(result.model.iloc[0], result.baseline.iloc[0])
        self.assertEqual(result.baseline_id.iloc[0], "M4")
        self.assertEqual(result.auroc_delta.iloc[0], .015)
        pd.testing.assert_frame_equal(result, named_table(result, strict=True))

    def test_custom_output_keeps_encoder_and_original_key(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            raw = pd.DataFrame([dict(model="AMRDrugFiLM", auroc=.8)]).set_index("model")
            save_named_summary(raw, run, encoder="fingerprint")
            summary = pd.read_csv(run / "model_summary.csv")
            history = History(run, "AMRDrugFiLM", 3, stage="pretrain", encoder="fingerprint")
            history.record(1, .42)
            with history.path.open(newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["model"], summary.model.iloc[0])
            self.assertIn("ECFP", row["model"])
            self.assertNotIn("GINE", row["model"])
            self.assertEqual(row["model_id"], "AMRDrugFiLM")
            self.assertEqual(history.path.parent.name, row["model_id"])
            self.assertEqual(raw.index.tolist(), ["AMRDrugFiLM"])

    def test_review_catalog(self):
        catalog = Path(__file__).resolve().parents[1] / "docs/research_review/model_names.csv"
        with catalog.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)
        self.assertEqual({r["run"] for r in rows if r["run"].endswith("_two_stage")},
                         {"m5_two_stage", "amr_hetero_sage_two_stage",
                          "gine_sage_skip_two_stage", "amr_model_c_two_stage"})
        for row in rows:
            self.assertEqual(row["model"], model_name(row["model_id"], row["run"],
                                                       stage=row["protocol"], strict=True))


if __name__ == "__main__":
    unittest.main()
