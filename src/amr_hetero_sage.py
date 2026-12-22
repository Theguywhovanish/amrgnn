"""Heterogeneous GraphSAGE AMR model over isolate kNN, drug similarity, and bipartite pair edges."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from src.amr_drug_film import (
    IsolateBranch,
    build_drug_graphs,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph

__all__ = [
    "AMRHeteroSAGEModel",
    "HeteroGraphSAGE",
    "HeteroGraphSAGEConv",
    "build_drug_graphs",
    "build_drug_similarity_graph",
    "build_isolate_knn_graph",
    "ensure_rdkit",
    "load_antibiotic_smiles",
]

EDGE_TYPES = (
    ("isolate", "knn", "isolate"),
    ("drug", "sim", "drug"),
    ("isolate", "res", "drug"),
    ("drug", "rev_res", "isolate"),
)


def build_drug_similarity_graph(
    drugs: Sequence[str],
    smiles_by_drug: dict[str, str] | None = None,
    top_k: int = 4,
    fp_size: int = 2048,
    radius: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a symmetric top-k Tanimoto similarity graph over antibiotics from SMILES."""
    ensure_rdkit()
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    if smiles_by_drug is None:
        smiles_by_drug = load_antibiotic_smiles(drugs)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    fps = []
    for drug in drugs:
        mol = Chem.MolFromSmiles(smiles_by_drug[drug])
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES for {drug}: {smiles_by_drug[drug]!r}")
        fps.append(gen.GetFingerprint(mol))

    n = len(drugs)
    sim = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        row = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        sim[i] = np.asarray(row, dtype=np.float32)
    np.fill_diagonal(sim, 0.0)

    k = min(top_k, max(0, n - 1))
    adj = np.zeros_like(sim)
    if k > 0:
        for i in range(n):
            nbrs = np.argsort(-sim[i], kind="stable")[:k]
            for j in nbrs:
                if sim[i, j] > 0:
                    adj[i, j] = sim[i, j]
                    adj[j, i] = sim[i, j]

    src, dst = np.nonzero(adj)
    if len(src) == 0:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_weight = torch.tensor(adj[src, dst], dtype=torch.float32)
    return edge_index, edge_weight


def build_isolate_knn_graph(
    adj_matrices: Sequence[np.ndarray],
    top_k: int = 10,
) -> torch.Tensor:
    """Combine SNP and FCGR adjacency matrices into a symmetric isolate kNN edge_index."""
    combined = np.zeros_like(adj_matrices[0], dtype=np.float32)
    for mat in adj_matrices:
        combined += (mat != 0).astype(np.float32)
    np.fill_diagonal(combined, 0.0)

    n = combined.shape[0]
    k = min(top_k, max(0, n - 1))
    keep = np.zeros((n, n), dtype=bool)
    if k > 0:
        for i in range(n):
            row = combined[i]
            pos = np.flatnonzero(row > 0)
            if len(pos) <= k:
                nbrs = pos
            else:
                nbrs = pos[np.argsort(-row[pos], kind="stable")[:k]]
            keep[i, nbrs] = True
            keep[nbrs, i] = True
    src, dst = np.nonzero(keep)
    if len(src) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)


def _mean_aggregate(
    x_src: torch.Tensor,
    edge_index: torch.Tensor,
    num_dst: int,
    edge_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    out = x_src.new_zeros((num_dst, x_src.shape[1]))
    if edge_index.numel() == 0:
        return out
    src, dst = edge_index[0], edge_index[1]
    msg = x_src[src]
    if edge_weight is not None:
        w = edge_weight.to(msg.dtype).unsqueeze(1)
        out.index_add_(0, dst, msg * w)
        denom = x_src.new_zeros((num_dst, 1))
        denom.index_add_(0, dst, w)
    else:
        out.index_add_(0, dst, msg)
        denom = torch.bincount(dst, minlength=num_dst).to(msg.dtype).unsqueeze(1)
    return out / denom.clamp_min(1.0)


class HeteroGraphSAGEConv(nn.Module):
    """Single Heterogeneous GraphSAGE message-passing layer over isolate and drug nodes."""

    def __init__(self, hidden_dim: int = 128, edge_types: Sequence[tuple[str, str, str]] = EDGE_TYPES):
        super().__init__()
        self.edge_types = tuple(edge_types)
        self.self_lin = nn.ModuleDict({
            "isolate": nn.Linear(hidden_dim, hidden_dim),
            "drug": nn.Linear(hidden_dim, hidden_dim),
        })
        self.rel_lin = nn.ModuleDict({
            "__".join(et): nn.Linear(hidden_dim, hidden_dim, bias=False)
            for et in self.edge_types
        })
        self.norms = nn.ModuleDict({
            "isolate": nn.LayerNorm(hidden_dim),
            "drug": nn.LayerNorm(hidden_dim),
        })

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        out_dict = {
            ntype: self.self_lin[ntype](feat)
            for ntype, feat in x_dict.items()
        }
        for et in self.edge_types:
            if et not in edge_index_dict:
                continue
            src_type, _, dst_type = et
            edge_index = edge_index_dict[et]
            edge_weight = None if edge_weight_dict is None else edge_weight_dict.get(et)
            agg = _mean_aggregate(
                x_dict[src_type],
                edge_index,
                x_dict[dst_type].shape[0],
                edge_weight=edge_weight,
            )
            out_dict[dst_type] = out_dict[dst_type] + self.rel_lin["__".join(et)](agg)

        return {
            ntype: self.norms[ntype](feat)
            for ntype, feat in out_dict.items()
        }


class HeteroGraphSAGE(nn.Module):
    """2-layer 128-d Heterogeneous GraphSAGE encoder."""

    def __init__(self, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.ModuleList([
            HeteroGraphSAGEConv(hidden_dim=hidden_dim)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        h = x_dict
        for idx, layer in enumerate(self.layers):
            h_next = layer(h, edge_index_dict, edge_weight_dict)
            if idx < len(self.layers) - 1:
                h = {k: self.dropout(torch.relu(v)) for k, v in h_next.items()}
            else:
                h = {k: torch.relu(v) for k, v in h_next.items()}
        return h


class AMRHeteroSAGEModel(nn.Module):
    """Isolate encoder + Drug GINE -> HeteroGraphSAGE (2x128-d) -> Pair MLP decoder."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        drug_graphs: Sequence,
        hidden_dim: int = 128,
        sage_layers: int = 2,
        sage_dropout: float = 0.2,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
        decoder_dropout: float = 0.25,
    ):
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even (got {hidden_dim})")
        self.hidden_dim = hidden_dim
        self.n_drugs = n_drugs

        # IsolateBranch with width=hidden_dim//2 produces hidden_dim (128-d) isolate embeddings.
        self.isolate_encoder = IsolateBranch(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            width=hidden_dim // 2,
        )
        self.drug_gine = MolecularEncoder(
            hidden_dim=gine_hidden_dim,
            num_layers=gine_layers,
            dropout=gine_dropout,
        )
        self.drug_proj = nn.Sequential(
            nn.LayerNorm(self.drug_gine.output_dim),
            nn.Linear(self.drug_gine.output_dim, hidden_dim),
        )
        self._register_drug_catalog(drug_graphs)

        self.hetero_sage = HeteroGraphSAGE(
            hidden_dim=hidden_dim,
            num_layers=sage_layers,
            dropout=sage_dropout,
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(decoder_dropout),
            nn.Linear(hidden_dim, 1),
        )
        self._drug_branch_frozen = False

    def freeze_drug_branch(self) -> None:
        """Freeze drug GINE encoder and projection for Stage 2 per-drug fine-tuning."""
        self._drug_branch_frozen = True
        for module in (self.drug_gine, self.drug_proj):
            for param in module.parameters():
                param.requires_grad_(False)
            module.eval()

    def unfreeze_drug_branch(self) -> None:
        self._drug_branch_frozen = False
        for module in (self.drug_gine, self.drug_proj):
            for param in module.parameters():
                param.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._drug_branch_frozen:
            self.drug_gine.eval()
            self.drug_proj.eval()
        return self

    def _register_drug_catalog(self, drug_graphs: Sequence) -> None:
        if len(drug_graphs) != self.n_drugs:
            raise ValueError(f"Expected {self.n_drugs} drug graphs, got {len(drug_graphs)}")
        xs, edge_indices, edge_attrs, atom_graphs = [], [], [], []
        node_offset = 0
        for drug_idx, graph in enumerate(drug_graphs):
            n_nodes = graph.x.shape[0]
            xs.append(graph.x)
            edge_indices.append(graph.edge_index + node_offset)
            edge_attrs.append(graph.edge_attr)
            atom_graphs.append(torch.full((n_nodes,), drug_idx, dtype=torch.long))
            node_offset += n_nodes
        self.register_buffer("drug_x", torch.cat(xs, dim=0))
        self.register_buffer("drug_edge_index", torch.cat(edge_indices, dim=1))
        self.register_buffer("drug_edge_attr", torch.cat(edge_attrs, dim=0))
        self.register_buffer("drug_atom_graph", torch.cat(atom_graphs, dim=0))

    def encode_all_drugs(self) -> torch.Tensor:
        batch = MolecularGraph(
            x=self.drug_x,
            edge_index=self.drug_edge_index,
            edge_attr=self.drug_edge_attr,
            batch=self.drug_atom_graph,
        )
        return self.drug_proj(self.drug_gine(batch))

    def encode_nodes(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        unitigs, graphs, annotations = inputs
        x_dict = {
            "isolate": self.isolate_encoder(unitigs, graphs, annotations),
            "drug": self.encode_all_drugs(),
        }
        return self.hetero_sage(x_dict, edge_index_dict, edge_weight_dict)

    def forward(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h_dict = self.encode_nodes(inputs, edge_index_dict, edge_weight_dict)
        pair_repr = torch.cat([h_dict["isolate"][nodes], h_dict["drug"][drug_indices]], dim=-1)
        return self.decoder(pair_repr).flatten()

    @torch.no_grad()
    def predict_proba(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return torch.sigmoid(
            self.forward(inputs, edge_index_dict, nodes, drug_indices, edge_weight_dict)
        )
