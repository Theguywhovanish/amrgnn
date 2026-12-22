"""Drug-conditioned FiLM AMR model combining isolate graphs/AMRFinder with GINE + ID dropout."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch
from torch import nn

from src.chemistry.molecular_encoder import MolecularEncoder, MolecularGraph, smiles_to_graph

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMILES_CSV = ROOT / "drug_smiles/antibiotic_smiles_20_drugs.csv"
ANTIBIOTIC_ALIASES = {
    "Cefuroxime": "Cefuroxime sodium",
    "Piperacillin": "Piperacillin/Tazobactam",
    "Trimethoprim": "Trimethoprim/Sulfamethoxazole",
}
ANTIBIOTIC_CLASSES = {
    "Amikacin": "Aminoglycoside",
    "Gentamicin": "Aminoglycoside",
    "Tobramycin": "Aminoglycoside",
    "Aztreonam": "Beta-lactam",
    "Cefazolin": "Beta-lactam",
    "Cefepime": "Beta-lactam",
    "Cefoxitin": "Beta-lactam",
    "Ceftazidime": "Beta-lactam",
    "Ceftriaxone": "Beta-lactam",
    "Cefuroxime": "Beta-lactam",
    "Cefuroxime sodium": "Beta-lactam",
    "Ampicillin": "Beta-lactam",
    "Ampicillin/Sulbactam": "Beta-lactam",
    "Imipenem": "Beta-lactam",
    "Meropenem": "Beta-lactam",
    "Piperacillin": "Beta-lactam",
    "Piperacillin/Tazobactam": "Beta-lactam",
    "Ciprofloxacin": "Fluoroquinolone",
    "Levofloxacin": "Fluoroquinolone",
    "Tetracycline": "Tetracycline",
    "Nitrofurantoin": "Nitrofuran",
    "Trimethoprim": "Folate-pathway",
    "Trimethoprim/Sulfamethoxazole": "Folate-pathway",
}


def ensure_rdkit():
    """Import RDKit, falling back to ABI-compatible local experiment deps if needed."""
    try:
        import rdkit  # noqa: F401
        from rdkit import Chem  # noqa: F401
        return
    except ImportError:
        pass

    candidate_dirs = [
        ROOT / "experiments/m4_drug_controls/deps",
        ROOT / "experiments/solubility_check/deps",
    ]
    for dep_dir in candidate_dirs:
        if not dep_dir.is_dir():
            continue
        dep_str = str(dep_dir)
        inserted = dep_str not in sys.path
        if inserted:
            sys.path.insert(0, dep_str)
        try:
            import importlib
            import rdkit
            importlib.reload(rdkit)
            from rdkit import Chem  # noqa: F401
            return
        except (ImportError, OSError):
            if inserted and dep_str in sys.path:
                sys.path.remove(dep_str)
            sys.modules.pop("rdkit", None)
    raise ImportError("RDKit is required for SMILES graph construction but could not be imported.")


def load_antibiotic_smiles(
    drugs: Sequence[str],
    csv_path: str | Path = DEFAULT_SMILES_CSV,
) -> dict[str, str]:
    """Load SMILES strings for each antibiotic using canonical aliases."""
    table = pd.read_csv(csv_path)
    lookup = {
        str(name).strip().lower().replace(" ", ""): str(smiles).strip()
        for name, smiles in zip(table["antibiotic"], table["smiles"])
    }
    resolved: dict[str, str] = {}
    for drug in drugs:
        key = ANTIBIOTIC_ALIASES.get(drug, drug).strip().lower().replace(" ", "")
        if key not in lookup or not lookup[key]:
            raise KeyError(f"No SMILES entry found for antibiotic {drug!r} in {csv_path}")
        resolved[drug] = lookup[key]
    return resolved


def build_drug_graphs(drugs: Sequence[str], smiles_by_drug: dict[str, str] | None = None) -> list:
    """Convert ordered antibiotic names to molecular graph objects."""
    ensure_rdkit()
    if smiles_by_drug is None:
        smiles_by_drug = load_antibiotic_smiles(drugs)
    return [smiles_to_graph(smiles_by_drug[drug]) for drug in drugs]


def build_drug_fingerprints(
    drugs: Sequence[str],
    smiles_by_drug: dict[str, str] | None = None,
    fp_size: int = 2048,
    radius: int = 2,
) -> torch.Tensor:
    """Compute L2-normalized Morgan fingerprints for ordered antibiotics."""
    import numpy as np

    ensure_rdkit()
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    if smiles_by_drug is None:
        smiles_by_drug = load_antibiotic_smiles(drugs)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    rows = []
    for drug in drugs:
        mol = Chem.MolFromSmiles(smiles_by_drug[drug])
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES for {drug}: {smiles_by_drug[drug]!r}")
        rows.append(generator.GetFingerprintAsNumPy(mol))
    tensor = torch.tensor(np.stack(rows), dtype=torch.float32)
    return nn.functional.normalize(tensor, dim=-1)


class _SparseGCN(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(adjacency, x @ self.weight) + self.bias


class _LowRankFusion(nn.Module):
    def __init__(self, width: int, output: int, rank: int = 4):
        super().__init__()
        self.first = nn.Parameter(torch.empty(rank, width + 1, output))
        self.second = nn.Parameter(torch.empty(rank, width + 1, output))
        self.weights = nn.Parameter(torch.empty(1, rank))
        self.bias = nn.Parameter(torch.zeros(1, output))
        for param in (self.first, self.second, self.weights):
            nn.init.xavier_normal_(param)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        one = torch.ones(len(a), 1, device=a.device, dtype=a.dtype)
        left = torch.cat([one, a], dim=1) @ self.first
        right = torch.cat([one, b], dim=1) @ self.second
        product = left * right
        return (self.weights @ product.permute(1, 0, 2)).squeeze(1) + self.bias


class GenomicBranch(nn.Module):
    """Existing two-branch SNP + FCGR GCN encoder with rank-4 multimodal fusion."""

    def __init__(self, n_unitigs: int, width: int = 64):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.ModuleList([
                _SparseGCN(n_unitigs, 128),
                nn.LayerNorm(128),
                _SparseGCN(128, 128),
                nn.LayerNorm(128),
            ])
            for _ in range(2)
        ])
        self.dropout = nn.Dropout(0.5)
        self.fusion = _LowRankFusion(128, width, rank=4)

    def forward(self, x: torch.Tensor, graphs: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(graphs) != len(self.branches):
            raise ValueError(f"Expected {len(self.branches)} graphs (SNP, FCGR), got {len(graphs)}")
        embeddings = []
        for layers, adjacency in zip(self.branches, graphs):
            h = x
            for conv, norm in ((layers[0], layers[1]), (layers[2], layers[3])):
                h = self.dropout(torch.relu(norm(conv(h, adjacency))))
            embeddings.append(h)
        return self.fusion(*embeddings)


class IsolateBranch(nn.Module):
    """Existing isolate branch: genomic graphs + AMRFinder encoder + gated fusion."""

    def __init__(self, n_unitigs: int, n_amr: int, width: int = 64):
        super().__init__()
        self.width = width
        self.output_dim = 2 * width
        self.genomic = GenomicBranch(n_unitigs, width)
        self.amr = nn.Sequential(
            nn.Linear(n_amr, width, bias=False),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.gate = nn.Linear(2 * width, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.norm = nn.LayerNorm(2 * width)

    def forward(
        self,
        unitigs: torch.Tensor,
        graphs: Sequence[torch.Tensor],
        annotations: torch.Tensor,
        nodes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        joined = torch.cat([self.genomic(unitigs, graphs), self.amr(annotations)], dim=1)
        scales = 2.0 * self.gate(joined).sigmoid()
        fused = joined * scales.repeat_interleave(self.width, dim=1)
        repr_all = self.norm(fused)
        return repr_all if nodes is None else repr_all[nodes]


class AntibioticBranch(nn.Module):
    """New antibiotic branch: SMILES -> GINE (or Morgan FP) + ID embedding with random ID dropout."""

    def __init__(
        self,
        n_drugs: int,
        drug_dim: int = 64,
        drug_encoder: str = "gine",
        drug_graphs: Sequence | None = None,
        drug_fingerprints: torch.Tensor | None = None,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
        id_dropout: float = 0.5,
    ):
        super().__init__()
        if not 0.0 <= id_dropout <= 1.0:
            raise ValueError(f"id_dropout must be in [0, 1], got {id_dropout}")
        if drug_encoder not in ("gine", "fingerprint"):
            raise ValueError(f"Unsupported drug_encoder {drug_encoder!r}; expected 'gine' or 'fingerprint'")
        self.n_drugs = n_drugs
        self.drug_dim = drug_dim
        self.drug_encoder = drug_encoder
        self.id_dropout = float(id_dropout)

        if drug_encoder == "gine":
            self.gine = MolecularEncoder(
                hidden_dim=gine_hidden_dim,
                num_layers=gine_layers,
                dropout=gine_dropout,
            )
            self.structure_proj = nn.Sequential(
                nn.LayerNorm(self.gine.output_dim),
                nn.Linear(self.gine.output_dim, drug_dim),
            )
            self.register_buffer("drug_fingerprints", None)
        else:
            if drug_fingerprints is None:
                raise ValueError("drug_fingerprints must be provided when drug_encoder='fingerprint'")
            if drug_fingerprints.shape[0] != n_drugs:
                raise ValueError(f"Expected {n_drugs} fingerprints, got {drug_fingerprints.shape[0]}")
            self.gine = None
            self.structure_proj = nn.Sequential(
                nn.LayerNorm(drug_fingerprints.shape[1]),
                nn.Linear(drug_fingerprints.shape[1], drug_dim),
            )
            self.register_buffer("drug_fingerprints", drug_fingerprints.float())

        self.id_embedding = nn.Embedding(n_drugs, drug_dim)
        nn.init.normal_(self.id_embedding.weight, std=0.1)

        if drug_graphs is not None and drug_encoder == "gine":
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

    def _encode_catalog_subset(self, unique_drugs: torch.Tensor) -> torch.Tensor:
        if self.drug_x is None:
            raise RuntimeError("No drug_graphs registered; supply drug_batch explicitly.")
        if len(unique_drugs) == self.n_drugs and torch.equal(
            unique_drugs, torch.arange(self.n_drugs, device=unique_drugs.device)
        ):
            batch = MolecularGraph(
                x=self.drug_x,
                edge_index=self.drug_edge_index,
                edge_attr=self.drug_edge_attr,
                batch=self.drug_atom_graph,
            )
            return self.structure_proj(self.gine(batch))

        # Slice only the unique drugs requested so held-out drugs never affect BatchNorm1d.
        atom_mask = (self.drug_atom_graph.unsqueeze(1) == unique_drugs.unsqueeze(0)).any(dim=1)
        kept_nodes = atom_mask.nonzero(as_tuple=True)[0]
        remap_node = torch.full(
            (self.drug_x.shape[0],), -1, dtype=torch.long, device=unique_drugs.device
        )
        remap_node[kept_nodes] = torch.arange(len(kept_nodes), device=unique_drugs.device)

        remap_graph = torch.full(
            (self.n_drugs,), -1, dtype=torch.long, device=unique_drugs.device
        )
        remap_graph[unique_drugs] = torch.arange(len(unique_drugs), device=unique_drugs.device)

        edge_mask = (self.drug_edge_graph.unsqueeze(1) == unique_drugs.unsqueeze(0)).any(dim=1)
        sub_edge_index = remap_node[self.drug_edge_index[:, edge_mask]]
        batch = MolecularGraph(
            x=self.drug_x[kept_nodes],
            edge_index=sub_edge_index,
            edge_attr=self.drug_edge_attr[edge_mask],
            batch=remap_graph[self.drug_atom_graph[kept_nodes]],
        )
        return self.structure_proj(self.gine(batch))

    def _apply_id_dropout(self, id_vec: torch.Tensor) -> torch.Tensor:
        if not self.training or self.id_dropout == 0.0:
            return id_vec
        if self.id_dropout >= 1.0:
            return torch.zeros_like(id_vec)
        keep_prob = 1.0 - self.id_dropout
        keep_mask = (
            torch.rand((id_vec.shape[0], 1), device=id_vec.device) < keep_prob
        ).to(id_vec.dtype)
        return id_vec * (keep_mask / keep_prob)

    def forward(
        self,
        drug_indices: torch.Tensor,
        use_id: bool = True,
        drug_batch=None,
    ) -> torch.Tensor:
        if self.drug_encoder == "fingerprint":
            if drug_batch is not None:
                struct_vec = self.structure_proj(drug_batch.to(self.id_embedding.weight.device))
                if struct_vec.shape[0] != drug_indices.shape[0]:
                    struct_vec = struct_vec[drug_indices]
            else:
                struct_vec = self.structure_proj(self.drug_fingerprints[drug_indices])
        elif drug_batch is not None:
            struct_vec = self.structure_proj(self.gine(drug_batch))
            if struct_vec.shape[0] != drug_indices.shape[0]:
                struct_vec = struct_vec[drug_indices]
        else:
            unique_drugs, inverse = torch.unique(drug_indices, sorted=True, return_inverse=True)
            struct_vec = self._encode_catalog_subset(unique_drugs)[inverse]

        if not use_id:
            return struct_vec
        id_vec = self._apply_id_dropout(self.id_embedding(drug_indices))
        return struct_vec + id_vec

    @torch.no_grad()
    def extract_embeddings(self, use_id: bool = False) -> torch.Tensor:
        """Return [n_drugs, drug_dim] CPU embeddings in eval mode."""
        was_training = self.training
        self.eval()
        try:
            idx = torch.arange(self.n_drugs, device=self.id_embedding.weight.device)
            return self.forward(idx, use_id=use_id).cpu()
        finally:
            self.train(was_training)


class FiLMFusion(nn.Module):
    """Drug-conditioned FiLM modulation of isolate features: x * (1 + tanh(gamma(d))) + beta(d)."""

    def __init__(self, drug_dim: int = 64, isolate_dim: int = 128):
        super().__init__()
        self.gamma = nn.Linear(drug_dim, isolate_dim, bias=False)
        self.beta = nn.Linear(drug_dim, isolate_dim, bias=False)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, isolate_repr: torch.Tensor, drug_embedding: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.gamma(drug_embedding).tanh()
        shift = self.beta(drug_embedding)
        return isolate_repr * scale + shift


class AMRDrugFiLMModel(nn.Module):
    """Two-stage AMR prediction model with SMILES->GINE + ID-dropout FiLM conditioning."""

    def __init__(
        self,
        n_unitigs: int,
        n_amr: int,
        n_drugs: int,
        drug_graphs: Sequence | None = None,
        drug_encoder: str = "gine",
        drug_fingerprints: torch.Tensor | None = None,
        width: int = 64,
        trunk_dim: int = 32,
        gine_hidden_dim: int = 128,
        gine_layers: int = 3,
        gine_dropout: float = 0.1,
        id_dropout: float = 0.5,
    ):
        super().__init__()
        self.width = width
        self.isolate_branch = IsolateBranch(n_unitigs=n_unitigs, n_amr=n_amr, width=width)
        self.drug_branch = AntibioticBranch(
            n_drugs=n_drugs,
            drug_dim=width,
            drug_encoder=drug_encoder,
            drug_graphs=drug_graphs,
            drug_fingerprints=drug_fingerprints,
            gine_hidden_dim=gine_hidden_dim,
            gine_layers=gine_layers,
            gine_dropout=gine_dropout,
            id_dropout=id_dropout,
        )
        self.film = FiLMFusion(drug_dim=width, isolate_dim=self.isolate_branch.output_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.isolate_branch.output_dim, trunk_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Linear(trunk_dim, 1)
        self._drug_branch_frozen = False
        self._film_frozen = False

    def freeze_drug_branch(self, freeze_film: bool = False) -> None:
        """Freeze the antibiotic branch (and optionally FiLM) for Stage 2 fine-tuning."""
        self._drug_branch_frozen = True
        self._film_frozen = freeze_film
        for param in self.drug_branch.parameters():
            param.requires_grad_(False)
        self.drug_branch.eval()
        if freeze_film:
            for param in self.film.parameters():
                param.requires_grad_(False)
            self.film.eval()

    def unfreeze_drug_branch(self) -> None:
        """Restore trainability of the antibiotic branch and FiLM fusion."""
        self._drug_branch_frozen = False
        self._film_frozen = False
        for param in self.drug_branch.parameters():
            param.requires_grad_(True)
        for param in self.film.parameters():
            param.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._drug_branch_frozen:
            self.drug_branch.eval()
        if self._film_frozen:
            self.film.eval()
        return self

    def forward(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        use_id: bool = True,
        drug_batch=None,
    ) -> torch.Tensor:
        unitigs, graphs, annotations = inputs
        isolate_repr = self.isolate_branch(unitigs, graphs, annotations, nodes=nodes)
        if self._drug_branch_frozen:
            with torch.no_grad():
                drug_emb = self.drug_branch(drug_indices, use_id=use_id, drug_batch=drug_batch)
        else:
            drug_emb = self.drug_branch(drug_indices, use_id=use_id, drug_batch=drug_batch)
        modulated = self.film(isolate_repr, drug_emb)
        hidden = self.trunk(modulated)
        return self.classifier(hidden).flatten()

    @torch.no_grad()
    def extract_drug_embeddings(self, use_id: bool = False) -> torch.Tensor:
        return self.drug_branch.extract_embeddings(use_id=use_id)

    @torch.no_grad()
    def predict_proba(
        self,
        inputs: tuple[torch.Tensor, Sequence[torch.Tensor], torch.Tensor],
        nodes: torch.Tensor,
        drug_indices: torch.Tensor,
        use_id: bool = True,
        drug_batch=None,
    ) -> torch.Tensor:
        return torch.sigmoid(
            self.forward(inputs, nodes, drug_indices, use_id=use_id, drug_batch=drug_batch)
        )
