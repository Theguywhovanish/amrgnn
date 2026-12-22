"""Regression tests for scripts/audit_all_model_families.py."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_all_model_families import (  # noqa: E402
    OUT_DEFAULT,
    audit_directory_collisions,
    build_model_registry,
)


class AuditAllModelFamiliesTests(unittest.TestCase):
    def test_registry_covers_all_eight_families(self) -> None:
        reg = build_model_registry()
        ids = {r["family_id"] for r in reg}
        expected = {
            "amr_gnn_amrfinder",
            "M4",
            "M5",
            "gine_film",
            "gine_cross_attn",
            "hetero_sage",
            "gine_sage_skip",
            "model_c",
        }
        self.assertEqual(ids, expected)
        for row in reg:
            for key in ("display_name", "architecture", "input_modalities", "fusion_method", "supported_modes", "runner_path", "artifacts"):
                self.assertTrue(bool(str(row[key]).strip()), f"Missing {key} for {row['family_id']}")

    def test_detects_cross_attn_directory_collision(self) -> None:
        collisions = audit_directory_collisions()
        by_dir = {c["directory"].replace("\\", "/"): c for c in collisions}
        self.assertIn("experiments/amr_drug_cross_attn", by_dir)
        self.assertTrue(by_dir["experiments/amr_drug_cross_attn"]["collision_detected"])
        self.assertEqual(by_dir["experiments/amr_drug_cross_attn"]["manifest_mode"], "two_stage")

    def test_generated_outputs_exist_and_are_complete(self) -> None:
        for fname in ("REPORT.md", "model_registry.csv", "macro_metrics.csv", "per_antibiotic_metrics.csv", "per_fold_metrics.csv", "paired_differences.csv", "audit_findings.json"):
            path = OUT_DEFAULT / fname
            self.assertTrue(path.is_file(), f"Missing output: {path}")
        macro = pd.read_csv(OUT_DEFAULT / "macro_metrics.csv")
        self.assertEqual(set(macro.track), {"joint_10fold", "two_stage_10fold"})
        self.assertEqual(len(macro), 10)
        findings = json.loads((OUT_DEFAULT / "audit_findings.json").read_text(encoding="utf-8"))
        self.assertTrue(all(v["duplicate_pairs"] == 0 for v in findings["joint_checks"].values()))
        self.assertTrue(all(v["val_test_id_overlap"] == 0 for v in findings["two_stage_checks"].values()))


if __name__ == "__main__":
    unittest.main()
