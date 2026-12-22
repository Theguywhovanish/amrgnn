"""Unit and integration tests for Model C (HeteroGraphSAGE context + bidirectional cross-attention)."""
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

from run_amr_model_c import fit_model_c  # noqa: E402
from src.amr_model_c import (  # noqa: E402
    AMRModelC,
    build_drug_graphs,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from tests.test_amr_drug_film import EIGHTEEN_DRUGS, _make_norm_adj  # noqa: E402


class AMRModelCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_rdkit()
        cls.smiles = load_antibiotic_smiles(EIGHTEEN_DRUGS)
        cls.drug_graphs = build_drug_graphs(EIGHTEEN_DRUGS, cls.smiles)

    def test_context_tokens_attention_masks_and_gradient_flow(self) -> None:
        torch.manual_seed(42)
        n_iso, n_unitigs, n_amr, n_drugs = 16, 20, 12, 18
        model = AMRModelC(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=self.drug_graphs,
            d_model=64,
            n_amr_tokens=4,
            sage_hidden_dim=128,
            sage_layers=2,
            num_heads=4,
            attn_layers=1,
        )
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 1), _make_norm_adj(n_iso, 2)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        inputs = (unitigs, graphs, amr)

        iso_knn = build_isolate_knn_graph([g.to_dense().numpy() for g in graphs], top_k=4)
        drug_sim, drug_weight = build_drug_similarity_graph(EIGHTEEN_DRUGS, self.smiles, top_k=4)
        edge_dict = {
            ("isolate", "knn", "isolate"): iso_knn,
            ("drug", "sim", "drug"): drug_sim,
        }
        weight_dict = {("drug", "sim", "drug"): drug_weight}

        nodes = torch.arange(n_iso)
        drugs = torch.arange(n_iso) % n_drugs
        targets = (torch.rand(n_iso) > 0.5).float()

        model.eval()
        with torch.no_grad():
            ctx = model.encode_context(inputs, edge_dict, weight_dict)
            logits, attn = model.decode_pairs(ctx, nodes, drugs, return_attention=True)

        self.assertEqual(tuple(logits.shape), (n_iso,))
        # Isolate tokens: T=6 modality tokens + 1 context token = 7
        self.assertEqual(tuple(attn[0]["iso_to_atom"].shape)[1], 7)
        # Drug tokens: max_atoms + 1 context token
        max_atoms = ctx["atom_tokens"].shape[1]
        self.assertEqual(tuple(attn[0]["iso_to_atom"].shape)[2], max_atoms + 1)
        self.assertEqual(tuple(attn[0]["atom_to_iso"].shape), (n_iso, max_atoms + 1, 7))

        # Verify padded atom positions receive zero attention while drug context token is unmasked
        atom_valid_with_ctx = torch.cat(
            [ctx["atom_valid"][drugs], torch.ones((n_iso, 1), dtype=torch.bool)], dim=1
        )
        pad_mask = (~atom_valid_with_ctx).unsqueeze(1).expand(-1, 7, -1)
        self.assertTrue(
            torch.allclose(
                attn[0]["iso_to_atom"][pad_mask],
                torch.zeros_like(attn[0]["iso_to_atom"][pad_mask]),
            )
        )

        # Verify end-to-end gradient flow into every branch
        model.train()
        logits = model(inputs, edge_dict, nodes, drugs, weight_dict)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        self.assertGreater(model.isolate_encoder.branches[0][0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.isolate_encoder.amr_encoder[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.drug_gine.layers[0].nn[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.hetero_sage.layers[0].rel_lin["isolate__knn__isolate"].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.hetero_sage.layers[0].rel_lin["drug__sim__drug"].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.cross_attn_layers[0].iso_to_atom.in_proj_weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.cross_attn_layers[0].atom_to_iso.in_proj_weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.head[1].weight.grad.abs().sum().item(), 0.0)

    def test_fit_model_c_chunked_cpu_and_cuda(self) -> None:
        torch.manual_seed(77)
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            n_iso, n_unitigs, n_amr, n_drugs = 24, 18, 10, 6
            sub_drugs = EIGHTEEN_DRUGS[:n_drugs]
            sub_graphs = self.drug_graphs[:n_drugs]
            unitigs = (torch.rand(n_iso, n_unitigs, device=device) > 0.5).float()
            graphs = [_make_norm_adj(n_iso, 3).to(device), _make_norm_adj(n_iso, 4).to(device)]
            amr = (torch.rand(n_iso, n_amr, device=device) > 0.6).float()
            inputs = (unitigs, graphs, amr)

            iso_knn = build_isolate_knn_graph(
                [g.to_dense().cpu().numpy() for g in graphs], top_k=4
            ).to(device)
            drug_sim, drug_weight = build_drug_similarity_graph(sub_drugs, self.smiles, top_k=3)
            edge_dict = {
                ("isolate", "knn", "isolate"): iso_knn,
                ("drug", "sim", "drug"): drug_sim.to(device),
            }
            weight_dict = {("drug", "sim", "drug"): drug_weight.to(device)}

            model = AMRModelC(
                n_unitigs=n_unitigs,
                n_amr=n_amr,
                n_drugs=n_drugs,
                drug_graphs=sub_graphs,
            ).to(device)

            nodes = torch.arange(20, device=device).repeat_interleave(n_drugs)
            drugs = torch.arange(n_drugs, device=device).repeat(20)
            y = ((nodes + drugs) % 2).float()
            parts = (
                torch.arange(0, 72, device=device),
                torch.arange(72, 96, device=device),
                torch.arange(96, 120, device=device),
            )
            p_test, p_val, epoch = fit_model_c(
                model, inputs, edge_dict, weight_dict, nodes, drugs, y, parts, n_drugs,
                max_epochs=3, patience=3, chunk_size=32,
            )
            self.assertGreaterEqual(epoch, 1)
            self.assertEqual(p_test.shape, (24,))
            self.assertEqual(p_val.shape, (24,))
            self.assertTrue(((p_test >= 0.0) & (p_test <= 1.0)).all())

    def test_freeze_drug_branch_stays_frozen_and_eval(self) -> None:
        torch.manual_seed(123)
        n_iso, n_unitigs, n_amr, n_drugs = 12, 16, 8, 4
        model = AMRModelC(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=self.drug_graphs[:n_drugs],
        )
        model.freeze_drug_branch()
        model.train(True)

        self.assertFalse(model.drug_gine.training)
        self.assertFalse(model.atom_proj.training)
        self.assertFalse(model.drug_node_proj.training)
        self.assertTrue(model.hetero_sage.training)
        self.assertTrue(model.head.training)

        for module in (model.drug_gine, model.atom_proj, model.drug_node_proj):
            for param in module.parameters():
                self.assertFalse(param.requires_grad)

        frozen_params = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if name.startswith(("drug_gine.", "atom_proj.", "drug_node_proj."))
        }
        frozen_buffers = {
            name: buf.detach().clone()
            for name, buf in model.named_buffers()
            if name.startswith(("drug_gine.", "atom_proj.", "drug_node_proj.")) and buf.is_floating_point()
        }

        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 5), _make_norm_adj(n_iso, 6)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        inputs = (unitigs, graphs, amr)
        iso_knn = build_isolate_knn_graph([g.to_dense().numpy() for g in graphs], top_k=3)
        drug_sim, drug_weight = build_drug_similarity_graph(EIGHTEEN_DRUGS[:n_drugs], self.smiles, top_k=2)
        edge_dict = {
            ("isolate", "knn", "isolate"): iso_knn,
            ("drug", "sim", "drug"): drug_sim,
        }
        weight_dict = {("drug", "sim", "drug"): drug_weight}

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        nodes = torch.arange(n_iso)
        drugs = torch.zeros(n_iso, dtype=torch.long)
        targets = (torch.rand(n_iso) > 0.5).float()
        opt.zero_grad()
        logits = model(inputs, edge_dict, nodes, drugs, weight_dict)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        opt.step()

        for name, param in model.named_parameters():
            if name in frozen_params:
                self.assertTrue(torch.equal(param, frozen_params[name]), f"Frozen param changed: {name}")
                self.assertIsNone(param.grad, f"Frozen param received grad: {name}")
        for name, buf in model.named_buffers():
            if name in frozen_buffers:
                self.assertTrue(torch.equal(buf, frozen_buffers[name]), f"Frozen buffer changed: {name}")

        model.unfreeze_drug_branch()
        model.train(True)
        self.assertTrue(model.drug_gine.training)
        self.assertTrue(model.atom_proj.training)
        self.assertTrue(model.drug_node_proj.training)
        for module in (model.drug_gine, model.atom_proj, model.drug_node_proj):
            for param in module.parameters():
                self.assertTrue(param.requires_grad)


if __name__ == "__main__":
    unittest.main()
