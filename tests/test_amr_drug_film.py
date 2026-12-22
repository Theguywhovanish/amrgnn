"""Unit and integration tests for the SMILES-GINE + ID-dropout FiLM AMR architecture."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from src.amr_drug_film import (  # noqa: E402
    AMRDrugFiLMModel,
    AntibioticBranch,
    FiLMFusion,
    build_drug_fingerprints,
    build_drug_graphs,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from plot_drug_embeddings import save_drug_embedding_diagnostic  # noqa: E402
from src.chemistry.molecular_encoder import (  # noqa: E402
    MolecularEncoder,
    batch_molecular_graphs,
    smiles_to_graph,
)
from run_amr_drug_film import fit_film  # noqa: E402


EIGHTEEN_DRUGS = [
    "Amikacin",
    "Aztreonam",
    "Cefazolin",
    "Cefepime",
    "Cefoxitin",
    "Ceftazidime",
    "Ceftriaxone",
    "Cefuroxime",
    "Ciprofloxacin",
    "Gentamicin",
    "Imipenem",
    "Levofloxacin",
    "Meropenem",
    "Nitrofurantoin",
    "Piperacillin",
    "Tetracycline",
    "Tobramycin",
    "Trimethoprim",
]


def _make_norm_adj(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = (torch.rand((n, n), generator=gen) > 0.7).float()
    raw = ((raw + raw.t()) > 0).float()
    raw.fill_diagonal_(1.0)
    deg = raw.sum(dim=1)
    norm = raw / deg.sqrt().unsqueeze(1) / deg.sqrt().unsqueeze(0)
    return norm.to_sparse().coalesce()


class AMRDrugFiLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_rdkit()
        cls.smiles = load_antibiotic_smiles(EIGHTEEN_DRUGS)
        cls.drug_graphs = build_drug_graphs(EIGHTEEN_DRUGS, cls.smiles)

    def test_smiles_parsing_and_encoder_parameter_count(self) -> None:
        self.assertEqual(len(self.drug_graphs), 18)
        batch = batch_molecular_graphs(self.drug_graphs)
        encoder = MolecularEncoder()
        self.assertEqual(encoder.parameter_count(), 118275)
        encoder.eval()
        out = encoder(batch)
        self.assertEqual(tuple(out.shape), (18, 256))
        self.assertTrue(torch.isfinite(out).all())
        with self.assertRaises(ValueError):
            smiles_to_graph("")
        with self.assertRaises(ValueError):
            smiles_to_graph("not_a_smiles!!!")

    def test_structured_id_dropout_and_cold_drug_mode(self) -> None:
        torch.manual_seed(42)
        branch = AntibioticBranch(n_drugs=18, drug_dim=64, drug_graphs=self.drug_graphs, id_dropout=0.5)
        branch.eval()
        drug_idx = torch.arange(18).repeat(4)  # 72 samples
        with torch.no_grad():
            struct_only = branch(drug_idx, use_id=False)
            full_eval_a = branch(drug_idx, use_id=True)
            full_eval_b = branch(drug_idx, use_id=True)
            self.assertTrue(torch.allclose(full_eval_a, full_eval_b))
            self.assertFalse(torch.allclose(full_eval_a, struct_only))

        branch.train()
        # Disable GINE dropout temporarily to isolate structured ID dropout behavior.
        branch.gine.eval()
        with torch.no_grad():
            mixed = branch(drug_idx, use_id=True)
            diff = (mixed - struct_only).abs().sum(dim=1)
            dropped = (diff == 0).sum().item()
            kept = (diff > 0).sum().item()
            self.assertGreater(dropped, 10)
            self.assertGreater(kept, 10)
            expected_kept = 2.0 * branch.id_embedding(drug_idx[diff > 0])
            self.assertTrue(torch.allclose(mixed[diff > 0] - struct_only[diff > 0], expected_kept, atol=1e-5))

        # Cold-drug subset encoding matches eval full-catalog output and accepts arbitrary unseen graphs.
        branch.eval()
        subset_idx = torch.tensor([2, 7, 2, 15], dtype=torch.long)
        with torch.no_grad():
            subset_out = branch(subset_idx, use_id=False)
            self.assertTrue(torch.allclose(subset_out, struct_only[subset_idx], atol=1e-5))
            unseen_batch = batch_molecular_graphs([smiles_to_graph("CCO"), smiles_to_graph("CC(=O)O")])
            unseen_out = branch(torch.tensor([0, 1]), use_id=False, drug_batch=unseen_batch)
            self.assertEqual(tuple(unseen_out.shape), (2, 64))
            self.assertTrue(torch.isfinite(unseen_out).all())

    def test_film_identity_start_and_gradient_flow(self) -> None:
        torch.manual_seed(7)
        film = FiLMFusion(drug_dim=64, isolate_dim=128)
        iso = torch.randn(10, 128)
        drug = torch.randn(10, 64)
        self.assertTrue(torch.allclose(film(iso, drug), iso))

        n_iso, n_unitigs, n_amr = 24, 32, 16
        model = AMRDrugFiLMModel(n_unitigs, n_amr, n_drugs=18, drug_graphs=self.drug_graphs, id_dropout=0.5)
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 1), _make_norm_adj(n_iso, 2)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        nodes = torch.arange(n_iso)
        drugs = torch.arange(n_iso) % 18
        targets = (torch.rand(n_iso) > 0.5).float()

        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for step in range(2):
            opt.zero_grad()
            logits = model((unitigs, graphs, amr), nodes, drugs, use_id=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            if step == 1:
                self.assertIsNotNone(model.drug_branch.id_embedding.weight.grad)
                self.assertGreater(model.drug_branch.id_embedding.weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(model.drug_branch.structure_proj[1].weight.grad.abs().sum().item(), 0.0)
                self.assertGreater(model.drug_branch.gine.layers[0].nn[0].weight.grad.abs().sum().item(), 0.0)
            opt.step()

    def test_stage2_freeze_keeps_drug_branch_weights_and_bn_frozen(self) -> None:
        torch.manual_seed(11)
        n_iso, n_unitigs, n_amr = 20, 24, 12
        model = AMRDrugFiLMModel(n_unitigs, n_amr, n_drugs=18, drug_graphs=self.drug_graphs, id_dropout=0.5)
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 3), _make_norm_adj(n_iso, 4)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        nodes = torch.arange(n_iso)
        single_drug = torch.full((n_iso,), 6, dtype=torch.long)
        targets = (torch.rand(n_iso) > 0.5).float()

        model.freeze_drug_branch(freeze_film=False)
        self.assertTrue(all(not p.requires_grad for p in model.drug_branch.parameters()))
        # Calling model.train(True) must not un-eval frozen drug_branch.
        model.train(True)
        self.assertFalse(model.drug_branch.training)
        self.assertFalse(model.drug_branch.gine.training)

        before_weights = {k: v.detach().clone() for k, v in model.drug_branch.state_dict().items()}
        before_trunk = model.trunk[0].weight.detach().clone()

        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(3):
            model.train()
            opt.zero_grad()
            logits = model((unitigs, graphs, amr), nodes, single_drug, use_id=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            opt.step()

        for key, prev in before_weights.items():
            self.assertTrue(torch.equal(model.drug_branch.state_dict()[key], prev), f"Changed: {key}")
        self.assertFalse(torch.equal(model.trunk[0].weight, before_trunk))

    def test_two_stage_fit_end_to_end(self) -> None:
        torch.manual_seed(99)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            n_iso, n_unitigs, n_amr, n_drugs = 36, 20, 10, 6
            graphs_subset = self.drug_graphs[:n_drugs]
            unitigs = (torch.rand(n_iso, n_unitigs, device=device) > 0.5).float()
            graphs = [_make_norm_adj(n_iso, 5).to(device), _make_norm_adj(n_iso, 6).to(device)]
            amr = (torch.rand(n_iso, n_amr, device=device) > 0.6).float()
            inputs = (unitigs, graphs, amr)

            model = AMRDrugFiLMModel(
                n_unitigs, n_amr, n_drugs=n_drugs, drug_graphs=graphs_subset, id_dropout=0.5
            ).to(device)

            s_nodes = torch.arange(20, device=device).repeat_interleave(n_drugs)
            s_drugs = torch.arange(n_drugs, device=device).repeat(20)
            s_y = (torch.rand(len(s_nodes), device=device) > 0.5).float()
            fit_film(model, inputs, s_nodes, s_drugs, s_y, (torch.arange(len(s_nodes), device=device), None, None), n_drugs, fixed_updates=3)

            model.freeze_drug_branch()
            t_nodes = torch.arange(n_iso, device=device)
            t_drugs = torch.full((n_iso,), 2, dtype=torch.long, device=device)
            t_y = torch.tensor(([0.0, 1.0] * (n_iso // 2)), device=device)
            parts = (
                torch.arange(0, 20, device=device),
                torch.arange(20, 28, device=device),
                torch.arange(28, 36, device=device),
            )
            probs, epoch, val_probs = fit_film(
                model, inputs, t_nodes, t_drugs, t_y, parts, n_drugs, max_epochs=4, patience=3, return_validation=True
            )
            self.assertGreaterEqual(epoch, 1)
            self.assertEqual(probs.shape, (8,))
            self.assertEqual(val_probs.shape, (8,))
            self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_fingerprint_encoder_and_embedding_diagnostic(self) -> None:
        import tempfile

        fps = build_drug_fingerprints(EIGHTEEN_DRUGS, self.smiles)
        self.assertEqual(tuple(fps.shape), (18, 2048))
        model = AMRDrugFiLMModel(
            n_unitigs=16,
            n_amr=8,
            n_drugs=18,
            drug_encoder="fingerprint",
            drug_fingerprints=fps,
            id_dropout=0.5,
        )
        struct_emb = model.extract_drug_embeddings(use_id=False)
        comb_emb = model.extract_drug_embeddings(use_id=True)
        self.assertEqual(tuple(struct_emb.shape), (18, 64))
        self.assertEqual(tuple(comb_emb.shape), (18, 64))
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp_dir:
            report = save_drug_embedding_diagnostic(
                struct_emb.numpy(),
                comb_emb.numpy(),
                EIGHTEEN_DRUGS,
                tmp_dir,
                prefix="test_diag",
            )
            self.assertTrue((Path(tmp_dir) / "test_diag.png").is_file())
            self.assertTrue((Path(tmp_dir) / "test_diag.json").is_file())
            self.assertIn("cosine_gap", report["structure_only"])


if __name__ == "__main__":
    unittest.main()
