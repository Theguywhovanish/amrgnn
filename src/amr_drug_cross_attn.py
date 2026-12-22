"""Bidirectional cross-attention AMR model over isolate tokens and drug atom tokens."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from src.amr_drug_film import (
    _SparseGCN,
    build_drug_graphs,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph

__all__ = [
    "AMRDrugCrossAttentionModel",
    "BidirectionalCrossAttentionBlock",
    "DrugAtomEncoder",
    "IsolateTokenEncoder",
    "build_drug_graphs",
    "ensure_rdkit",
    "load_antibiotic_smiles",
]


class IsolateTokenEncoder(nn.Module):
    """Encode SNP graph, FCGR graph, and AMRFinder features into T isolate tokens."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        d_model: int = 64,
        n_amr_tokens: int = 4,
        gcn_hidden: int = 128,
        gcn_dropout: float = 0.5,
        amr_dropout: float = 0.3,
    ):
        super().__init__()
        if n_amr_tokens < 1:
            raise ValueError(f"n_amr_tokens must be >= 1, got {n_amr_tokens}")
        self.d_model = d_model
        self.n_amr_tokens = n_amr_tokens
        self.num_tokens = 2 + n_amr_tokens

        self.branches = nn.ModuleList([
            nn.ModuleList([
                _SparseGCN(n_unitigs, gcn_hidden),
                nn.LayerNorm(gcn_hidden),
                _SparseGCN(gcn_hidden, gcn_hidden),
                nn.LayerNorm(gcn_hidden),
            ])
            for _ in range(2)
        ])
        self.gcn_dropout = nn.Dropout(gcn_dropout)
        self.graph_projs = nn.ModuleList([
            nn.Linear(gcn_hidden, d_model),
            nn.Linear(gcn_hidden, d_model),
        ])
        self.amr_encoder = nn.Sequential(
            nn.Linear(n_amr, n_amr_tokens * d_model, bias=False),
            nn.ReLU(),
            nn.Dropout(amr_dropout),
        )
        self.token_type = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        unitigs: torch.Tensor,
        graphs: Sequence[torch.Tensor],
        annotations: torch.Tensor,
        nodes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(graphs) != len(self.branches):
            raise ValueError(f"Expected {len(self.branches)} graphs (SNP, FCGR), got {len(graphs)}")

        graph_tokens = []
        for layers, adjacency, proj in zip(self.branches, graphs, self.graph_projs):
            h = unitigs
            for conv, norm in ((layers[0], layers[1]), (layers[2], layers[3])):
                h = self.gcn_dropout(torch.relu(norm(conv(h, adjacency))))
            if nodes is not None:
                h = h[nodes]
            graph_tokens.append(proj(h).unsqueeze(1))

        amr_in = annotations if nodes is None else annotations[nodes]
        amr_tokens = self.amr_encoder(amr_in).view(amr_in.shape[0], self.n_amr_tokens, self.d_model)
        tokens = torch.cat([*graph_tokens, amr_tokens], dim=1)
        tokens = self.norm(tokens + self.token_type)
        valid_mask = torch.ones((tokens.shape[0], self.num_tokens), dtype=torch.bool, device=tokens.device)
        return tokens, valid_mask


class DrugAtomEncoder(nn.Module):
    """Encode antibiotic SMILES molecular graphs into padded per-atom token sequences."""

    def __init__(
        self,
        n_drugs: int,
        d_model: int = 64,
        drug_graphs: Sequence | None = None,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_drugs = n_drugs
        self.d_model = d_model
        self.gine = MolecularEncoder(
            hidden_dim=gine_hidden_dim,
            num_layers=gine_layers,
            dropout=gine_dropout,
        )
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(gine_hidden_dim),
            nn.Linear(gine_hidden_dim, d_model),
        )

        if drug_graphs is not None:
            if len(drug_graphs) != n_drugs:
                raise ValueError(f"Expected {n_drugs} drug graphs, got {len(drug_graphs)}")
            self._register_drug_catalog(drug_graphs)
        else:
            self.register_buffer("drug_x", None)
            self.register_buffer("drug_edge_index", None)
            self.register_buffer("drug_edge_attr", None)
            self.register_buffer("drug_atom_graph", None)
            self.register_buffer("drug_edge_graph", None)

    def _register_drug_catalog(self, drug_graphs: Sequence) -> None:
        xs, edge_indices, edge_attrs, atom_graphs, edge_graphs = [], [], [], [], []
        node_offset = 0
        for drug_idx, graph in enumerate(drug_graphs):
            n_nodes = graph.x.shape[0]
            n_edges = graph.edge_index.shape[1]
            xs.append(graph.x)
            edge_indices.append(graph.edge_index + node_offset)
            edge_attrs.append(graph.edge_attr)
            atom_graphs.append(torch.full((n_nodes,), drug_idx, dtype=torch.long))
            edge_graphs.append(torch.full((n_edges,), drug_idx, dtype=torch.long))
            node_offset += n_nodes
        self.register_buffer("drug_x", torch.cat(xs, dim=0))
        self.register_buffer("drug_edge_index", torch.cat(edge_indices, dim=1))
        self.register_buffer("drug_edge_attr", torch.cat(edge_attrs, dim=0))
        self.register_buffer("drug_atom_graph", torch.cat(atom_graphs, dim=0))
        self.register_buffer("drug_edge_graph", torch.cat(edge_graphs, dim=0))

    def _subset_batch(self, unique_drugs: torch.Tensor) -> MolecularGraph:
        if self.drug_x is None:
            raise RuntimeError("No drug_graphs registered; supply drug_batch explicitly.")
        if len(unique_drugs) == self.n_drugs and torch.equal(
            unique_drugs, torch.arange(self.n_drugs, device=unique_drugs.device)
        ):
            return MolecularGraph(
                x=self.drug_x,
                edge_index=self.drug_edge_index,
                edge_attr=self.drug_edge_attr,
                batch=self.drug_atom_graph,
            )

        atom_mask = (self.drug_atom_graph.unsqueeze(1) == unique_drugs.unsqueeze(0)).any(dim=1)
        kept_nodes = atom_mask.nonzero(as_tuple=True)[0]
        remap_node = torch.full(
            (self.drug_x.shape[0],), -1, dtype=torch.long, device=unique_drugs.device
        )
        remap_node[kept_nodes] = torch.arange(len(kept_nodes), device=unique_drugs.device)
        remap_graph = torch.full((self.n_drugs,), -1, dtype=torch.long, device=unique_drugs.device)
        remap_graph[unique_drugs] = torch.arange(len(unique_drugs), device=unique_drugs.device)
        edge_mask = (self.drug_edge_graph.unsqueeze(1) == unique_drugs.unsqueeze(0)).any(dim=1)
        return MolecularGraph(
            x=self.drug_x[kept_nodes],
            edge_index=remap_node[self.drug_edge_index[:, edge_mask]],
            edge_attr=self.drug_edge_attr[edge_mask],
            batch=remap_graph[self.drug_atom_graph[kept_nodes]],
        )

    def _pack_atom_tokens(
        self, node_feats: torch.Tensor, batch_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Sort by graph index in case an external batch is not contiguous by graph.
        if batch_idx.numel() > 1 and (batch_idx[1:] < batch_idx[:-1]).any():
            order = torch.argsort(batch_idx, stable=True)
            batch_idx = batch_idx[order]
            node_feats = node_feats[order]
        num_graphs = int(batch_idx.max().item()) + 1 if batch_idx.numel() else 0
        counts = torch.bincount(batch_idx, minlength=num_graphs)
        max_atoms = int(counts.max().item()) if counts.numel() else 0
        starts = torch.cumsum(counts, dim=0) - counts
        atom_pos = torch.arange(batch_idx.shape[0], device=batch_idx.device) - starts[batch_idx]

        padded = node_feats.new_zeros((num_graphs, max_atoms, self.d_model))
        valid_mask = torch.zeros((num_graphs, max_atoms), dtype=torch.bool, device=batch_idx.device)
        padded[batch_idx, atom_pos] = node_feats
        valid_mask[batch_idx, atom_pos] = True
        return padded, valid_mask

    def forward(
        self,
        drug_indices: torch.Tensor,
        drug_batch=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if drug_batch is not None:
            node_feats, batch_idx = self.gine.forward_nodes(drug_batch)
            padded, valid_mask = self._pack_atom_tokens(self.atom_proj(node_feats), batch_idx)
            if padded.shape[0] != drug_indices.shape[0]:
                return padded[drug_indices], valid_mask[drug_indices]
            return padded, valid_mask

        unique_drugs, inverse = torch.unique(drug_indices, sorted=True, return_inverse=True)
        batch = self._subset_batch(unique_drugs)
        node_feats, batch_idx = self.gine.forward_nodes(batch)
        padded, valid_mask = self._pack_atom_tokens(self.atom_proj(node_feats), batch_idx)
        return padded[inverse], valid_mask[inverse]


class BidirectionalCrossAttentionBlock(nn.Module):
    """Symmetric cross-attention where isolate tokens and atom tokens query each other."""

    def __init__(
        self,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        ffn_mult: int = 2,
    ):
        super().__init__()
        self.norm_iso_q = nn.LayerNorm(d_model)
        self.norm_atom_kv = nn.LayerNorm(d_model)
        self.iso_to_atom = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.norm_atom_q = nn.LayerNorm(d_model)
        self.norm_iso_kv = nn.LayerNorm(d_model)
        self.atom_to_iso = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.drop = nn.Dropout(dropout)
        self.norm_iso_ffn = nn.LayerNorm(d_model)
        self.iso_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        self.norm_atom_ffn = nn.LayerNorm(d_model)
        self.atom_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(
        self,
        iso_tokens: torch.Tensor,
        iso_valid_mask: torch.Tensor,
        atom_tokens: torch.Tensor,
        atom_valid_mask: torch.Tensor,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        iso_q = self.norm_iso_q(iso_tokens)
        atom_kv = self.norm_atom_kv(atom_tokens)
        iso_delta, iso_attn = self.iso_to_atom(
            iso_q,
            atom_kv,
            atom_kv,
            key_padding_mask=~atom_valid_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )

        atom_q = self.norm_atom_q(atom_tokens)
        iso_kv = self.norm_iso_kv(iso_tokens)
        atom_delta, atom_attn = self.atom_to_iso(
            atom_q,
            iso_kv,
            iso_kv,
            key_padding_mask=~iso_valid_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )

        iso_out = iso_tokens + self.drop(iso_delta)
        iso_out = iso_out + self.drop(self.iso_ffn(self.norm_iso_ffn(iso_out)))
        iso_out = iso_out * iso_valid_mask.unsqueeze(-1).to(iso_out.dtype)

        atom_mask_f = atom_valid_mask.unsqueeze(-1).to(atom_tokens.dtype)
        atom_out = (atom_tokens + self.drop(atom_delta)) * atom_mask_f
        atom_out = (atom_out + self.drop(self.atom_ffn(self.norm_atom_ffn(atom_out)))) * atom_mask_f

        weights = {"iso_to_atom": iso_attn, "atom_to_iso": atom_attn} if need_weights else None
        return iso_out, atom_out, weights


def _masked_mean(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    mask_f = valid_mask.unsqueeze(-1).to(tokens.dtype)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (tokens * mask_f).sum(dim=1) / denom


class AMRDrugCrossAttentionModel(nn.Module):
    """Isolate tokens <-> Drug atom tokens bidirectional cross-attention AMR classifier."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        drug_graphs: Sequence | None = None,
        d_model: int = 64,
        n_amr_tokens: int = 4,
        gcn_hidden: int = 128,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
        num_heads: int = 4,
        attn_layers: int = 1,
        attn_dropout: float = 0.1,
        head_dropout: float = 0.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.isolate_encoder = IsolateTokenEncoder(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            d_model=d_model,
            n_amr_tokens=n_amr_tokens,
            gcn_hidden=gcn_hidden,
        )
        self.drug_encoder = DrugAtomEncoder(
            n_drugs=n_drugs,
            d_model=d_model,
            drug_graphs=drug_graphs,
            gine_hidden_dim=gine_hidden_dim,
            gine_layers=gine_layers,
            gine_dropout=gine_dropout,
        )
        self.cross_attn_layers = nn.ModuleList([
            BidirectionalCrossAttentionBlock(
                d_model=d_model,
                num_heads=num_heads,
                dropout=attn_dropout,
            )
            for _ in range(attn_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, 1),
        )
        self._drug_branch_frozen = False

    def freeze_drug_branch(self) -> None:
        self._drug_branch_frozen = True
        for param in self.drug_encoder.parameters():
            param.requires_grad_(False)
        self.drug_encoder.eval()

    def unfreeze_drug_branch(self) -> None:
        self._drug_branch_frozen = False
        for param in self.drug_encoder.parameters():
            param.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._drug_branch_frozen:
            self.drug_encoder.eval()
        return self

    def forward(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        drug_batch=None,
        return_attention: bool = False,
    ):
        unitigs, graphs, annotations = inputs
        iso_tokens, iso_valid = self.isolate_encoder(unitigs, graphs, annotations, nodes=nodes)
        if self._drug_branch_frozen:
            with torch.no_grad():
                atom_tokens, atom_valid = self.drug_encoder(drug_indices, drug_batch=drug_batch)
        else:
            atom_tokens, atom_valid = self.drug_encoder(drug_indices, drug_batch=drug_batch)

        attn_history = []
        for layer in self.cross_attn_layers:
            iso_tokens, atom_tokens, weights = layer(
                iso_tokens,
                iso_valid,
                atom_tokens,
                atom_valid,
                need_weights=return_attention,
            )
            if return_attention:
                attn_history.append(weights)

        iso_pooled = _masked_mean(iso_tokens, iso_valid)
        atom_pooled = _masked_mean(atom_tokens, atom_valid)
        logits = self.head(torch.cat([iso_pooled, atom_pooled], dim=-1)).flatten()
        if return_attention:
            return logits, attn_history
        return logits

    @torch.no_grad()
    def predict_proba(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        drug_batch=None,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(inputs, nodes, drug_indices, drug_batch=drug_batch))
