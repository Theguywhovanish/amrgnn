"""Unit and integration tests for the Heterogeneous GraphSAGE AMR model."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_amr_hetero_sage import _assert_disjoint_pairs, _bipartite_edges, fit_hetero_sage  # noqa: E402
from src.amr_hetero_sage import (  # noqa: E402
    AMRHeteroSAGEModel,
    build_drug_graphs,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from tests.test_amr_drug_film import EIGHTEEN_DRUGS, _make_norm_adj  # noqa: E402


class AMRHeteroSAGETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_rdkit()
        cls.smiles = load_antibiotic_smiles(EIGHTEEN_DRUGS)
        cls.drug_graphs = build_drug_graphs(EIGHTEEN_DRUGS, cls.smiles)

    def test_graph_builders_symmetry_and_weights(self) -> None:
        drug_edge_index, drug_weight = build_drug_similarity_graph(EIGHTEEN_DRUGS, self.smiles, top_k=4)
        self.assertGreater(drug_edge_index.shape[1], 0)
        self.assertEqual(drug_edge_index.shape[1], drug_weight.shape[0])
        self.assertTrue(((drug_weight > 0.0) & (drug_weight <= 1.0)).all())
        # No self-loops in drug similarity graph.
        self.assertTrue((drug_edge_index[0] != drug_edge_index[1]).all())

        rng = np.random.default_rng(12)
        a = (rng.random((16, 16)) > 0.7).astype(np.float32)
        b = (rng.random((16, 16)) > 0.7).astype(np.float32)
        a = np.maximum(a, a.T)
        b = np.maximum(b, b.T)
        iso_knn = build_isolate_knn_graph([a, b], top_k=5)
        self.assertGreater(iso_knn.shape[1], 0)
        self.assertTrue((iso_knn[0] != iso_knn[1]).all())

    def test_hetero_sage_forward_cold_drug_and_gradients(self) -> None:
        torch.manual_seed(31)
        n_iso, n_unitigs, n_amr, n_drugs = 20, 24, 12, 18
        model = AMRHeteroSAGEModel(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=self.drug_graphs,
            hidden_dim=128,
            sage_layers=2,
        )
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 1), _make_norm_adj(n_iso, 2)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        inputs = (unitigs, graphs, amr)

        iso_knn = build_isolate_knn_graph([g.to_dense().numpy() for g in graphs], top_k=4)
        drug_sim, drug_weight = build_drug_similarity_graph(EIGHTEEN_DRUGS, self.smiles, top_k=4)

        # Leave drug 0 (Amikacin) with zero bipartite edges to verify cold-drug propagation.
        bip_nodes = torch.arange(1, 18)
        bip_drugs = torch.arange(1, 18)
        bip_y = torch.ones(17)
        iso_to_drug, drug_to_iso = _bipartite_edges(bip_nodes, bip_drugs, bip_y)
        edge_dict = {
            ("isolate", "knn", "isolate"): iso_knn,
            ("drug", "sim", "drug"): drug_sim,
            ("isolate", "res", "drug"): iso_to_drug,
            ("drug", "rev_res", "isolate"): drug_to_iso,
        }
        weight_dict = {("drug", "sim", "drug"): drug_weight}

        h_dict = model.encode_nodes(inputs, edge_dict, weight_dict)
        self.assertEqual(tuple(h_dict["isolate"].shape), (n_iso, 128))
        self.assertEqual(tuple(h_dict["drug"].shape), (n_drugs, 128))
        self.assertTrue(torch.isfinite(h_dict["drug"][0]).all())

        nodes = torch.arange(n_iso)
        drugs = torch.arange(n_iso) % n_drugs
        targets = (torch.rand(n_iso) > 0.5).float()
        logits = model(inputs, edge_dict, nodes, drugs, weight_dict)
        self.assertEqual(tuple(logits.shape), (n_iso,))

        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        self.assertGreater(model.isolate_encoder.genomic.branches[0][0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.drug_gine.layers[0].nn[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.hetero_sage.layers[0].rel_lin["drug__sim__drug"].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.decoder[1].weight.grad.abs().sum().item(), 0.0)

    def test_fit_hetero_sage_cpu_and_cuda(self) -> None:
        torch.manual_seed(88)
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
            drug_sim = drug_sim.to(device)
            drug_weight = drug_weight.to(device)

            model = AMRHeteroSAGEModel(
                n_unitigs=n_unitigs,
                n_amr=n_amr,
                n_drugs=n_drugs,
                drug_graphs=sub_graphs,
            ).to(device)

            nodes = torch.arange(20, device=device).repeat_interleave(n_drugs)
            drugs = torch.arange(n_drugs, device=device).repeat(20)
            y = torch.tensor(([0.0, 1.0] * (len(nodes) // 2)), device=device)
            parts = (
                torch.arange(0, 72, device=device),
                torch.arange(72, 96, device=device),
                torch.arange(96, 120, device=device),
            )
            probs, epoch = fit_hetero_sage(
                model, inputs, iso_knn, drug_sim, drug_weight, nodes, drugs, y, parts, n_drugs, max_epochs=4, patience=3
            )
            self.assertGreaterEqual(epoch, 1)
            self.assertEqual(probs.shape, (24,))
            self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_duplicate_pair_rows_never_split_across_mp_and_sup(self) -> None:
        torch.manual_seed(99)
        n_iso, n_unitigs, n_amr, n_drugs = 12, 16, 8, 4
        model = AMRHeteroSAGEModel(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=self.drug_graphs[:n_drugs],
        )
        unitigs = (torch.rand(n_iso, n_unitigs) > 0.5).float()
        graphs = [_make_norm_adj(n_iso, 7), _make_norm_adj(n_iso, 8)]
        amr = (torch.rand(n_iso, n_amr) > 0.6).float()
        inputs = (unitigs, graphs, amr)
        iso_knn = build_isolate_knn_graph([g.to_dense().numpy() for g in graphs], top_k=3)
        drug_sim, drug_weight = build_drug_similarity_graph(EIGHTEEN_DRUGS[:n_drugs], self.smiles, top_k=2)

        # Create training data with triplicate measurements of the same (isolate, drug) pairs.
        base_nodes = torch.arange(8).repeat_interleave(n_drugs)
        base_drugs = torch.arange(n_drugs).repeat(8)
        base_y = torch.tensor(([0.0, 1.0] * (len(base_nodes) // 2)))
        train_nodes = base_nodes.repeat(3)
        train_drugs = base_drugs.repeat(3)
        train_y = base_y.repeat(3)

        val_nodes = torch.arange(8, 10).repeat_interleave(n_drugs)
        val_drugs = torch.arange(n_drugs).repeat(2)
        val_y = torch.tensor(([0.0, 1.0] * (len(val_nodes) // 2)))
        test_nodes = torch.arange(10, 12).repeat_interleave(n_drugs)
        test_drugs = torch.arange(n_drugs).repeat(2)
        test_y = torch.tensor(([0.0, 1.0] * (len(test_nodes) // 2)))

        nodes = torch.cat([train_nodes, val_nodes, test_nodes])
        drugs = torch.cat([train_drugs, val_drugs, test_drugs])
        y = torch.cat([train_y, val_y, test_y])
        n_tr = len(train_nodes)
        n_va = len(val_nodes)
        parts = (
            torch.arange(0, n_tr),
            torch.arange(n_tr, n_tr + n_va),
            torch.arange(n_tr + n_va, len(nodes)),
        )
        probs, _ = fit_hetero_sage(
            model, inputs, iso_knn, drug_sim, drug_weight, nodes, drugs, y, parts, n_drugs, max_epochs=3, patience=3
        )
        self.assertEqual(probs.shape, (len(test_nodes),))

        # Verify _assert_disjoint_pairs catches any direct pair overlap.
        with self.assertRaises(AssertionError):
            _assert_disjoint_pairs(
                torch.tensor([[0, 1], [1, 2]]),
                torch.tensor([0]),
                torch.tensor([1]),
                n_drugs,
            )

    def test_freeze_drug_branch_stays_frozen_and_eval(self) -> None:
        torch.manual_seed(123)
        n_iso, n_unitigs, n_amr, n_drugs = 12, 16, 8, 4
        model = AMRHeteroSAGEModel(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            n_drugs=n_drugs,
            drug_graphs=self.drug_graphs[:n_drugs],
        )
        model.freeze_drug_branch()
        model.train(True)

        self.assertFalse(model.drug_gine.training)
        self.assertFalse(model.drug_proj.training)
        self.assertTrue(model.hetero_sage.training)
        self.assertTrue(model.decoder.training)

        for module in (model.drug_gine, model.drug_proj):
            for param in module.parameters():
                self.assertFalse(param.requires_grad)

        frozen_params = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if name.startswith(("drug_gine.", "drug_proj."))
        }
        frozen_buffers = {
            name: buf.detach().clone()
            for name, buf in model.named_buffers()
            if name.startswith(("drug_gine.", "drug_proj.")) and buf.is_floating_point()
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
        self.assertTrue(model.drug_proj.training)
        for module in (model.drug_gine, model.drug_proj):
            for param in module.parameters():
                self.assertTrue(param.requires_grad)


if __name__ == "__main__":
    unittest.main()
