"""Unit and integration tests for the bidirectional isolate <-> atom cross-attention AMR model."""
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

from run_amr_drug_cross_attn import fit_cross_attn  # noqa: E402
from src.amr_drug_cross_attn import (  # noqa: E402
    AMRDrugCrossAttentionModel,
    DrugAtomEncoder,
    IsolateTokenEncoder,
    build_drug_graphs,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from src.chemistry.molecular_encoder import batch_molecular_graphs, smiles_to_graph  # noqa: E402
from tests.test_amr_drug_film import EIGHTEEN_DRUGS, _make_norm_adj  # noqa: E402


class AMRDrugCrossAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_rdkit()
        cls.smiles = load_antibiotic_smiles(EIGHTEEN_DRUGS)
        cls.drug_graphs = build_drug_graphs(EIGHTEEN_DRUGS, cls.smiles)

    def test_isolate_and_atom_token_shapes_and_masks(self) -> None:
        torch.manual_seed(13)
        n_iso, n_unitigs, n_amr = 12, 24, 10
        iso_enc = IsolateTokenEncoder(n_unitigs=n_unitigs, n_amr=n_amr, d_model=64, n_amr_tokens=4)
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 1), _make_norm_adj(n_iso, 2)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        nodes = torch.tensor([0, 3, 7, 11])
        iso_tokens, iso_valid = iso_enc(unitigs, graphs, amr, nodes=nodes)
        self.assertEqual(tuple(iso_tokens.shape), (4, 6, 64))
        self.assertEqual(tuple(iso_valid.shape), (4, 6))
        self.assertTrue(iso_valid.all())

        drug_enc = DrugAtomEncoder(n_drugs=18, d_model=64, drug_graphs=self.drug_graphs)
        drug_enc.eval()
        idx = torch.tensor([0, 10, 15])  # Amikacin, Ciprofloxacin, Tetracycline
        expected_atoms = [self.drug_graphs[i].x.shape[0] for i in idx.tolist()]
        with torch.no_grad():
            atom_tokens, atom_valid = drug_enc(idx)
        self.assertEqual(tuple(atom_tokens.shape), (3, max(expected_atoms), 64))
        self.assertEqual(atom_valid.sum(dim=1).tolist(), expected_atoms)
        # Padded slots must be exactly zero.
        self.assertTrue(torch.equal(atom_tokens[~atom_valid], torch.zeros_like(atom_tokens[~atom_valid])))

        # Unseen drug_batch support for cold-drug inference.
        unseen = batch_molecular_graphs([smiles_to_graph("CCO"), smiles_to_graph("c1ccccc1")])
        with torch.no_grad():
            unseen_tokens, unseen_valid = drug_enc(torch.tensor([0, 1]), drug_batch=unseen)
        self.assertEqual(tuple(unseen_tokens.shape), (2, 6, 64))
        self.assertEqual(unseen_valid.sum(dim=1).tolist(), [3, 6])

    def test_bidirectional_attention_and_gradient_flow(self) -> None:
        torch.manual_seed(21)
        n_iso, n_unitigs, n_amr = 16, 20, 12
        model = AMRDrugCrossAttentionModel(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=18,
            drug_graphs=self.drug_graphs,
            d_model=64,
            n_amr_tokens=4,
            num_heads=4,
            attn_layers=1,
        )
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 3), _make_norm_adj(n_iso, 4)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        nodes = torch.arange(n_iso)
        drugs = torch.tensor([i % 18 for i in range(n_iso)], dtype=torch.long)
        targets = (torch.rand(n_iso) > 0.5).float()

        model.eval()
        with torch.no_grad():
            logits, attn_list = model((unitigs, graphs, amr), nodes, drugs, return_attention=True)
            _, atom_valid = model.drug_encoder(drugs)
        self.assertEqual(tuple(logits.shape), (n_iso,))
        self.assertEqual(len(attn_list), 1)
        iso_to_atom = attn_list[0]["iso_to_atom"]
        atom_to_iso = attn_list[0]["atom_to_iso"]
        max_atoms = atom_valid.shape[1]
        self.assertEqual(tuple(iso_to_atom.shape), (n_iso, 6, max_atoms))
        self.assertEqual(tuple(atom_to_iso.shape), (n_iso, max_atoms, 6))
        # Attention to padded atom positions must be zero.
        pad_mask = (~atom_valid).unsqueeze(1).expand(-1, 6, -1)
        self.assertTrue(torch.allclose(iso_to_atom[pad_mask], torch.zeros_like(iso_to_atom[pad_mask])))

        # Single-drug vs multi-drug batch should produce identical logits for the same drug.
        with torch.no_grad():
            single_logit = model((unitigs, graphs, amr), nodes[:1], drugs[:1])
        self.assertTrue(torch.allclose(single_logit, logits[:1], atol=1e-5))

        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        opt.zero_grad()
        out = model((unitigs, graphs, amr), nodes, drugs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, targets)
        loss.backward()
        self.assertGreater(model.isolate_encoder.branches[0][0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.isolate_encoder.branches[1][0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.isolate_encoder.amr_encoder[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.drug_encoder.gine.layers[0].nn[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.cross_attn_layers[0].iso_to_atom.in_proj_weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.cross_attn_layers[0].atom_to_iso.in_proj_weight.grad.abs().sum().item(), 0.0)

    def test_fit_cross_attn_cpu_and_cuda(self) -> None:
        torch.manual_seed(77)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            n_iso, n_unitigs, n_amr, n_drugs = 30, 18, 10, 6
            unitigs = (torch.rand(n_iso, n_unitigs, device=device) > 0.5).float()
            graphs = [_make_norm_adj(n_iso, 5).to(device), _make_norm_adj(n_iso, 6).to(device)]
            amr = (torch.rand(n_iso, n_amr, device=device) > 0.6).float()
            inputs = (unitigs, graphs, amr)

            model = AMRDrugCrossAttentionModel(
                n_unitigs=n_unitigs,
                n_amr=n_amr,
                n_drugs=n_drugs,
                drug_graphs=self.drug_graphs[:n_drugs],
            ).to(device)

            nodes = torch.arange(20, device=device).repeat_interleave(n_drugs)
            drugs = torch.arange(n_drugs, device=device).repeat(20)
            y = torch.tensor(([0.0, 1.0] * (len(nodes) // 2)), device=device)
            parts = (
                torch.arange(0, 72, device=device),
                torch.arange(72, 96, device=device),
                torch.arange(96, 120, device=device),
            )
            probs, epoch = fit_cross_attn(
                model, inputs, nodes, drugs, y, parts, n_drugs, max_epochs=4, patience=3, batch_size=32
            )
            self.assertGreaterEqual(epoch, 1)
            self.assertEqual(probs.shape, (24,))
            self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
