"""Standalone molecular graph encoder using categorical GINE message passing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

try:
    from torch_geometric.data import Batch as _PyGBatch, Data as _PyGData
    from torch_geometric.nn import GINEConv as _PyGGINEConv, global_max_pool as _pyg_max_pool, global_mean_pool as _pyg_mean_pool
    _HAS_PYG = True
except ImportError:
    _PyGBatch = _PyGData = _PyGGINEConv = _pyg_max_pool = _pyg_mean_pool = None
    _HAS_PYG = False


@dataclass
class MolecularGraph:
    """Minimal graph container matching the PyG Data attributes used by MolecularEncoder."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    smiles: str | list[str] | None = None
    batch: torch.Tensor | None = None

    def to(self, device, non_blocking: bool = False) -> "MolecularGraph":
        return MolecularGraph(
            x=self.x.to(device, non_blocking=non_blocking),
            edge_index=self.edge_index.to(device, non_blocking=non_blocking),
            edge_attr=self.edge_attr.to(device, non_blocking=non_blocking),
            smiles=self.smiles,
            batch=None if self.batch is None else self.batch.to(device, non_blocking=non_blocking),
        )


class _PureGINEConv(nn.Module):
    """Pure-PyTorch GINEConv(nn, train_eps=True) equivalent to PyG's GINEConv."""

    def __init__(self, nn_module: nn.Module, eps: float = 0.0, train_eps: bool = True):
        super().__init__()
        self.nn = nn_module
        self.initial_eps = eps
        if train_eps:
            self.eps = nn.Parameter(torch.empty(1))
        else:
            self.register_buffer("eps", torch.empty(1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.eps.data.fill_(self.initial_eps)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = (1.0 + self.eps) * x
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            messages = torch.relu(x[src] + edge_attr)
            out = out.index_add(0, dst, messages)
        return self.nn(out)


def _pure_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    out = x.new_zeros((num_graphs, x.shape[1]))
    if num_graphs == 0:
        return out
    out.index_add_(0, batch, x)
    counts = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(x.dtype).unsqueeze(1)
    return out / counts


def _pure_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    if num_graphs == 0:
        return x.new_zeros((0, x.shape[1]))
    out = x.new_full((num_graphs, x.shape[1]), float("-inf"))
    out.scatter_reduce_(0, batch.unsqueeze(1).expand_as(x), x, reduce="amax", include_self=False)
    counts = torch.bincount(batch, minlength=num_graphs)
    if (counts == 0).any():
        out = out.masked_fill((counts == 0).unsqueeze(1), 0.0)
    return out


def batch_molecular_graphs(graphs: Sequence[object]):
    """Batch a sequence of molecular graphs for MolecularEncoder."""
    if not graphs:
        raise ValueError("graphs must be non-empty")
    if _HAS_PYG and all(isinstance(g, _PyGData) for g in graphs):
        return _PyGBatch.from_data_list(list(graphs))
    xs, edge_indices, edge_attrs, batches, smiles_list = [], [], [], [], []
    node_offset = 0
    for graph_idx, graph in enumerate(graphs):
        n_nodes = graph.x.shape[0]
        xs.append(graph.x)
        edge_indices.append(graph.edge_index + node_offset)
        edge_attrs.append(graph.edge_attr)
        batches.append(torch.full((n_nodes,), graph_idx, dtype=torch.long, device=graph.x.device))
        smiles_list.append(getattr(graph, "smiles", None))
        node_offset += n_nodes
    return MolecularGraph(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_attr=torch.cat(edge_attrs, dim=0),
        smiles=smiles_list,
        batch=torch.cat(batches, dim=0),
    )


def smiles_to_graph(smiles: str):
    """Convert one SMILES to a graph container; retain stereochemical atom/bond tags."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    atoms = [[min(atom.GetAtomicNum(), 118), int(atom.GetChiralTag())] for atom in mol.GetAtoms()]
    edge_index, edge_attr = [], []
    bond_types = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
    for bond in mol.GetBonds():
        features = [bond_types.get(bond.GetBondType(), 4), int(bond.GetStereo()), int(bond.GetIsConjugated()), int(bond.IsInRing())]
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.extend(((a, b), (b, a)))
        edge_attr.extend((features, features))
    x_tensor = torch.tensor(atoms, dtype=torch.long)
    edge_index_tensor = (
        torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        if edge_index
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_attr_tensor = (
        torch.tensor(edge_attr, dtype=torch.long)
        if edge_attr
        else torch.empty((0, 4), dtype=torch.long)
    )
    if _HAS_PYG:
        return _PyGData(x=x_tensor, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor, smiles=smiles)
    return MolecularGraph(x=x_tensor, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor, smiles=smiles)


class MolecularEncoder(nn.Module):
    """GINE encoder: graph -> concatenated mean/max pooled molecular embedding.

    Atom/bond embeddings and message-passing weights are randomly initialized;
    no pretrained weights are loaded. The interface accepts a Data/Batch or MolecularGraph.
    """
    def __init__(self, hidden_dim: int = 128, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.atom_number = nn.Embedding(119, hidden_dim, padding_idx=0)
        self.chirality = nn.Embedding(8, hidden_dim)
        self.bond_type = nn.Embedding(5, hidden_dim)
        self.bond_stereo = nn.Embedding(8, hidden_dim)
        self.bond_conjugated = nn.Embedding(2, hidden_dim)
        self.bond_in_ring = nn.Embedding(2, hidden_dim)
        conv_cls = _PyGGINEConv if _HAS_PYG else _PureGINEConv
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.layers.append(conv_cls(mlp, train_eps=True))
            self.norms.append(nn.BatchNorm1d(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        if _HAS_PYG:
            self._mean_pool, self._max_pool = _pyg_mean_pool, _pyg_max_pool
        else:
            self._mean_pool, self._max_pool = _pure_mean_pool, _pure_max_pool
        self.output_dim = 2 * hidden_dim

    def forward_nodes(self, graph) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-atom GINE embeddings [N_atoms, hidden_dim] and graph-index vector [N_atoms]."""
        x, edge_index, edge_attr = graph.x, graph.edge_index, graph.edge_attr
        x = self.atom_number(x[:, 0].clamp(0, 118)) + self.chirality(x[:, 1].clamp(0, 7))
        if edge_attr.numel():
            edge = (self.bond_type(edge_attr[:, 0].clamp(0, 4)) + self.bond_stereo(edge_attr[:, 1].clamp(0, 7))
                    + self.bond_conjugated(edge_attr[:, 2].clamp(0, 1)) + self.bond_in_ring(edge_attr[:, 3].clamp(0, 1)))
        else:
            edge = x.new_empty((0, self.hidden_dim))
        for conv, norm in zip(self.layers, self.norms):
            x = self.dropout(torch.relu(norm(conv(x, edge_index, edge))))
        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = x.new_zeros((x.shape[0],), dtype=torch.long)
        return x, batch

    def forward(self, graph):
        x, batch = self.forward_nodes(graph)
        return torch.cat((self._mean_pool(x, batch), self._max_pool(x, batch)), dim=-1)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
