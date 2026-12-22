"""Model C: HeteroGraphSAGE population context joined as tokens in bidirectional cross-attention."""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from src.amr_drug_cross_attn import (
    BidirectionalCrossAttentionBlock,
    IsolateTokenEncoder,
    _masked_mean,
    build_drug_graphs,
    ensure_rdkit,
    load_antibiotic_smiles,
)
from src.amr_hetero_sage import (
    HeteroGraphSAGE,
    build_drug_similarity_graph,
    build_isolate_knn_graph,
)
from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph

__all__ = [
    "AMRModelC",
    "build_drug_graphs",
    "build_drug_similarity_graph",
    "build_isolate_knn_graph",
    "ensure_rdkit",
    "load_antibiotic_smiles",
]


class AMRModelC(nn.Module):
    """Combines modality tokens, GINE atom tokens, and HeteroGraphSAGE context tokens.

    Flow (matches architecture diagram):
      - Isolate encoders (SNP, FCGR, AMR) -> T isolate modality tokens AND pooled isolate node vectors.
      - Drug GINE (SMILES graph) -> per-atom tokens AND pooled drug node vectors.
      - Pooled node vectors -> Heterogeneous graph -> HeteroGraphSAGE -> population context vectors.
      - Context vectors join as tokens on the isolate and drug sides.
      - Bidirectional cross-attention between (isolate + iso_ctx) tokens and (atom + drug_ctx) tokens.
      - Masked mean pool each side, concat, MLP head -> resistance probability.
    """

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        drug_graphs: Sequence,
        *,
        d_model: int = 64,
        n_amr_tokens: int = 4,
        gcn_hidden: int = 128,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
        sage_hidden_dim: int = 128,
        sage_layers: int = 2,
        sage_dropout: float = 0.2,
        num_heads: int = 4,
        attn_layers: int = 1,
        attn_dropout: float = 0.1,
        head_dropout: float = 0.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_drugs = n_drugs

        # Isolate side: SNP, FCGR, AMR modality tokens
        self.isolate_encoder = IsolateTokenEncoder(
            n_unitigs=n_unitigs,
            n_amr=n_amr,
            d_model=d_model,
            n_amr_tokens=n_amr_tokens,
            gcn_hidden=gcn_hidden,
        )
        # Pool isolate modality tokens into a single node vector for the hetero graph
        self.iso_node_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, sage_hidden_dim),
        )

        # Drug side: single shared GINE encoder produces both atom tokens and pooled vectors
        self.drug_gine = MolecularEncoder(
            hidden_dim=gine_hidden_dim,
            num_layers=gine_layers,
            dropout=gine_dropout,
        )
        self.atom_proj = nn.Sequential(
            nn.LayerNorm(gine_hidden_dim),
            nn.Linear(gine_hidden_dim, d_model),
        )
        self.drug_node_proj = nn.Sequential(
            nn.LayerNorm(self.drug_gine.output_dim),
            nn.Linear(self.drug_gine.output_dim, sage_hidden_dim),
        )
        self._register_drug_catalog(drug_graphs)

        # Population context: HeteroGraphSAGE over pooled isolate and drug node vectors
        self.hetero_sage = HeteroGraphSAGE(
            hidden_dim=sage_hidden_dim,
            num_layers=sage_layers,
            dropout=sage_dropout,
        )
        self.iso_ctx_proj = nn.Sequential(
            nn.LayerNorm(sage_hidden_dim),
            nn.Linear(sage_hidden_dim, d_model),
        )
        self.drug_ctx_proj = nn.Sequential(
            nn.LayerNorm(sage_hidden_dim),
            nn.Linear(sage_hidden_dim, d_model),
        )
        self.iso_ctx_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drug_ctx_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Shared bidirectional cross-attention with context vectors joined as tokens
        self.cross_attn_layers = nn.ModuleList([
            BidirectionalCrossAttentionBlock(
                d_model=d_model,
                num_heads=num_heads,
                dropout=attn_dropout,
            )
            for _ in range(attn_layers)
        ])

        # Pool, concat, MLP head
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, 1),
        )
        self._drug_branch_frozen = False

    def freeze_drug_branch(self) -> None:
        """Freeze drug GINE encoder and projections for Stage 2 per-drug fine-tuning."""
        self._drug_branch_frozen = True
        for module in (self.drug_gine, self.atom_proj, self.drug_node_proj):
            for param in module.parameters():
                param.requires_grad_(False)
            module.eval()

    def unfreeze_drug_branch(self) -> None:
        self._drug_branch_frozen = False
        for module in (self.drug_gine, self.atom_proj, self.drug_node_proj):
            for param in module.parameters():
                param.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._drug_branch_frozen:
            self.drug_gine.eval()
            self.atom_proj.eval()
            self.drug_node_proj.eval()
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

    def _encode_all_drugs_once(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run shared GINE once over all catalog drugs -> (atom_padded, atom_valid, drug_pooled)."""
        batch = MolecularGraph(
            x=self.drug_x,
            edge_index=self.drug_edge_index,
            edge_attr=self.drug_edge_attr,
            batch=self.drug_atom_graph,
        )
        node_feats, batch_idx = self.drug_gine.forward_nodes(batch)
        pooled = torch.cat(
            (
                self.drug_gine._mean_pool(node_feats, batch_idx),
                self.drug_gine._max_pool(node_feats, batch_idx),
            ),
            dim=-1,
        )
        drug_node_vecs = self.drug_node_proj(pooled)

        # Pack variable-length atom tokens [n_drugs, max_atoms, d_model]
        atom_proj = self.atom_proj(node_feats)
        counts = torch.bincount(batch_idx, minlength=self.n_drugs)
        max_atoms = int(counts.max().item()) if counts.numel() else 0
        starts = torch.cumsum(counts, dim=0) - counts
        atom_pos = torch.arange(batch_idx.shape[0], device=batch_idx.device) - starts[batch_idx]

        padded = atom_proj.new_zeros((self.n_drugs, max_atoms, self.d_model))
        valid_mask = torch.zeros((self.n_drugs, max_atoms), dtype=torch.bool, device=batch_idx.device)
        padded[batch_idx, atom_pos] = atom_proj
        valid_mask[batch_idx, atom_pos] = True
        return padded, valid_mask, drug_node_vecs

    def encode_context(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute full-graph encodings once per step so mini-batches reuse them."""
        unitigs, graphs, annotations = inputs
        # All isolate modality tokens [N_iso, T, d_model]
        all_iso_tokens, all_iso_valid = self.isolate_encoder(unitigs, graphs, annotations, nodes=None)
        iso_pooled = _masked_mean(all_iso_tokens, all_iso_valid)
        iso_node_vecs = self.iso_node_proj(iso_pooled)

        # Shared GINE over all drugs
        all_atom_tokens, all_atom_valid, drug_node_vecs = self._encode_all_drugs_once()

        # HeteroGraphSAGE population context
        h_dict = self.hetero_sage(
            {"isolate": iso_node_vecs, "drug": drug_node_vecs},
            edge_index_dict,
            edge_weight_dict,
        )
        iso_ctx = self.iso_ctx_proj(h_dict["isolate"]).unsqueeze(1) + self.iso_ctx_type
        drug_ctx = self.drug_ctx_proj(h_dict["drug"]).unsqueeze(1) + self.drug_ctx_type

        return {
            "iso_tokens": all_iso_tokens,
            "iso_valid": all_iso_valid,
            "iso_ctx": iso_ctx,
            "atom_tokens": all_atom_tokens,
            "atom_valid": all_atom_valid,
            "drug_ctx": drug_ctx,
        }

    def decode_pairs(
        self,
        ctx: dict[str, torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        return_attention: bool = False,
    ):
        """Join context vectors as tokens and run bidirectional cross-attention for requested pairs."""
        # Isolate side tokens: [B, T + 1, d_model]
        iso_tokens = torch.cat([ctx["iso_tokens"][nodes], ctx["iso_ctx"][nodes]], dim=1)
        iso_valid = torch.cat(
            [
                ctx["iso_valid"][nodes],
                torch.ones((len(nodes), 1), dtype=torch.bool, device=nodes.device),
            ],
            dim=1,
        )

        # Drug side tokens: [B, max_atoms + 1, d_model]
        atom_tokens = torch.cat([ctx["atom_tokens"][drug_indices], ctx["drug_ctx"][drug_indices]], dim=1)
        atom_valid = torch.cat(
            [
                ctx["atom_valid"][drug_indices],
                torch.ones((len(drug_indices), 1), dtype=torch.bool, device=drug_indices.device),
            ],
            dim=1,
        )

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

    def forward(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        edge_weight_dict: dict[tuple[str, str, str], torch.Tensor] | None = None,
        return_attention: bool = False,
    ):
        ctx = self.encode_context(inputs, edge_index_dict, edge_weight_dict)
        return self.decode_pairs(ctx, nodes, drug_indices, return_attention=return_attention)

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
