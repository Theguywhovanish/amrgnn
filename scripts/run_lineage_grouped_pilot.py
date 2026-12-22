"""Train the three matched GNN variants on lineage-grouped held-out isolates."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import select_paper_unitigs as selector
import train_combined_antibiotic_comparison as training
from audit_lineage_grouped_splits import LABELS, OUT
from run_combined_component_ablations import WithoutString
from train_combined_amr_pilot import Supplemented, prepare_annotations
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_fully_combined_mutations import ANNOT, MATRIX
from train_string_rs_exploratory import ROOT, load_inputs, metrics, save, sha
from train_joint_smiles import SmilesEncoder

DRUGS = ['Ciprofloxacin', 'Tetracycline']
MODELS = ['genomic', 'full_combined', 'without_STRING']
PARTITIONS = ['train', 'validation', 'test']
AMR_SMILES_TOKENS = {}
AMR_SMILES_VOCAB = 0


class PartitionedModel(nn.Module):
    """Use only the active partition's isolate graph for message passing."""

    def __init__(self, model, boundaries, graph_sets, genomic_only):
        super().__init__()
        self.model = model
        self.boundaries = boundaries
        self.graph_sets = graph_sets
        self.genomic_only = genomic_only

    @property
    def amr(self):
        # The shared smoke check expects a first projection with gradients.
        return self.model.branches[0] if self.genomic_only else self.model.amr

    def forward(self, unitigs, graphs, gene_features, indices, extra):
        first, last = int(indices.min()), int(indices.max())
        for (lo, hi), graph in zip(self.boundaries, self.graph_sets):
            if lo <= first and last < hi:
                x, local = unitigs[lo:hi], indices - lo
                if self.genomic_only:
                    return self.model(x, graph).flatten()[local]
                return self.model(x, graph, gene_features, local, extra)
        raise ValueError('One batch spans multiple graph partitions')


class AMRSmiles(nn.Module):
    """Genomic GNN + AMR/virulence features + one drug's SMILES embedding."""
    def __init__(self, n_unitigs, n_extra, tokens, vocab_size):
        super().__init__()
        self.genomic = Genomic(n_unitigs, 32)
        self.amr = nn.Sequential(nn.Linear(n_extra, 32), nn.ReLU(), nn.Dropout(.2))
        self.smiles = SmilesEncoder(vocab_size, 32)
        self.gate = nn.Sequential(nn.Linear(96, 3), nn.Sigmoid())
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 1))
        self.register_buffer('drug_tokens', torch.as_tensor(tokens, dtype=torch.long))

    def forward(self, unitigs, graphs, gene_features, indices, extra):
        genome = self.genomic(unitigs, graphs)[indices]
        protein = self.amr(extra)
        drug = self.smiles(self.drug_tokens.unsqueeze(0).expand(len(indices), -1))
        joined = torch.cat([genome, protein, drug], 1)
        gates = self.gate(joined)
        return self.head(joined * torch.repeat_interleave(gates, 32, dim=1)).flatten()


def train(plan, smoke):
    torch.set_num_threads(4)
    device = torch.device('cuda')
    assert torch.cuda.is_available()
    all_ids, all_genes, adjacency = load_inputs(device)
    gene_lookup = {ident: i for i, ident in enumerate(all_ids)}
    meta = json.loads((MATRIX / 'matrix.json').read_text())
    lookup = {ident: i for i, ident in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX / 'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    frames = []
    for name in ['snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv']:
        path = ROOT / 'data/edge_matrices' / name
        f = pd.read_csv(path, dtype=str)
        f = f.set_index(f.columns[0]).astype(np.float32)
        assert f.index.tolist() == f.columns.tolist()
        frames.append(f)
    mutations = pd.read_csv(ANNOT / 'mutation_calls.tsv', sep='\t', dtype=str, keep_default_na=False)
    calls = mutations.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    records = []
    result_root = OUT / ('smoke' if smoke else 'models')
    fold_count = len(next(iter(plan.values())))
    for fold in range(1, 2 if smoke else fold_count + 1):
        for drug in list(plan)[:1] if smoke else plan:
            split = plan[drug][fold - 1]
            ids = sum((split[k] for k in PARTITIONS), [])
            edges = np.cumsum([0] + [len(split[k]) for k in PARTITIONS])
            boundaries = list(zip(edges[:-1], edges[1:]))
            parts = [np.arange(lo, hi) for lo, hi in boundaries]
            selection = selector.OUT / f'split_{fold:02d}' / drug
            if smoke:
                # Existing unitig rows exercise the model only. No test scoring.
                selection = ROOT / 'experiments/paper_elastic_net_selection/split_01/Ciprofloxacin'
            else:
                receipt = json.loads((selection / 'complete.json').read_text())
                assert sha(selection / 'coefficients.tsv') == receipt['coefficients_sha256']
                assert json.loads((selection / 'split.json').read_text()) == split
            selected = selection / 'selected_unitigs.tsv'
            rows = pd.read_csv(selected, sep='\t').variant.to_numpy(dtype=np.int64)
            cols = np.array([lookup[s] for s in ids])
            bits = (packed[rows[:, None], cols[None, :] // 8] >> (cols[None, :] % 8)) & 1
            unitigs = torch.tensor(bits.T.copy(), device=device, dtype=torch.float32)
            graph_sets = [[normalized_adjacency(f.loc[split[k], split[k]].to_numpy()).to(device)
                           for f in frames] for k in PARTITIONS]
            genes = all_genes[[gene_lookup[s] for s in ids]]
            label_path = LABELS / f'labels_{drug}_patric_laboratory.csv'
            if not label_path.exists():
                label_path = LABELS / f'labels_{drug}_bvbrc_laboratory.csv'
            labels = pd.read_csv(label_path, dtype={'id': str})
            y = labels.set_index('id').loc[ids, drug].to_numpy(dtype=np.float32)
            assert all(set(y[p]) == {0, 1} for p in parts)
            shared = result_root / f'fold_{fold:02d}' / drug
            shared.mkdir(parents=True, exist_ok=True)
            extra, accessions, _, _ = prepare_annotations(ids, split, shared)
            symbols = sorted(set().union(*(calls.get(s, set()) for s in split['train'])))
            mutation = np.array([[g in calls.get(s, set()) for g in symbols] for s in ids], dtype=np.float32)
            extra = torch.cat([extra, torch.from_numpy(mutation)], dim=1)
            save(shared / 'inputs.json', dict(split=split, accessions=accessions, mutations=symbols,
                                              selected_sha256=sha(selected)))

            for name in MODELS:
                folder = shared / name
                folder.mkdir(exist_ok=True)
                result = folder / 'metrics.json'
                if result.exists() and not smoke:
                    records.append(json.loads(result.read_text()))
                    continue

                def build(n_unitigs, n_genes, gene_adj, n_extra):
                    if name == 'genomic':
                        model = Genomic(n_unitigs)
                    elif name == 'amr_smiles_gated':
                        model = AMRSmiles(n_unitigs, n_extra, AMR_SMILES_TOKENS[drug], AMR_SMILES_VOCAB)
                    elif name == 'without_STRING':
                        model = WithoutString(n_unitigs, n_genes, gene_adj, n_extra)
                    else:
                        model = Supplemented(n_unitigs, n_genes, gene_adj, n_extra)
                    return PartitionedModel(model, boundaries, graph_sets, name == 'genomic')

                # Reuse the established optimizer and checkpoint selection for all architectures.
                previous = training.Supplemented
                training.Supplemented = build
                try:
                    timing, prediction = training.train_model(
                        'combined_amr_virulence', drug, folder, unitigs, None, genes, adjacency,
                        extra, y, parts, device, smoke, folder / 'progress.json')
                finally:
                    training.Supplemented = previous
                save(folder / 'training_summary.json', timing)
                if smoke:
                    continue
                truth = y[parts[2]]
                score = dict(antibiotic=drug, fold=fold, model=name, **metrics(truth, prediction))
                pd.DataFrame(dict(isolate_id=split['test'], laboratory_label=truth.astype(int),
                                  probability=prediction)).to_csv(folder / 'test_predictions.csv', index=False)
                save(result, score)
                records.append(score)
                print('PILOT FIT COMPLETE', fold, drug, name, score['auroc'], flush=True)
    if not smoke:
        frame = pd.DataFrame(records)
        assert len(frame) == fold_count * len(plan) * len(MODELS)
        assert not frame.duplicated(['antibiotic', 'fold', 'model']).any()
        frame.to_csv(OUT / 'metrics.csv', index=False)
        summary = frame.groupby(['antibiotic', 'model'])[['auroc', 'balanced_accuracy', 'resistant_f1',
                                                          'resistant_recall', 'specificity']].mean()
        summary.to_csv(OUT / 'summary.csv')
        print(summary.round(3).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--all-antibiotics', action='store_true', help='Extend the existing pilot to all audited drugs')
    args = parser.parse_args()
    plans = json.loads((OUT / 'split_plan.json').read_text())
    plan = plans if args.all_antibiotics else {drug: plans[drug] for drug in DRUGS}
    audit = pd.read_csv(OUT / 'fold_audit.csv')
    assert audit[audit.antibiotic.isin(plan)][['susceptible', 'resistant']].min().min() >= 10
    selector.OUT = OUT / 'selection'
    if args.smoke:
        train(plan, True)
        return
    started = time.monotonic()
    n_selections = sum(map(len, plan.values()))
    n_models = n_selections * len(MODELS)
    stage = 'unitig_selection'
    try:
        save(OUT / 'pipeline_status.json', dict(status='running', stage=stage, planned_selections=n_selections,
                                                planned_models=n_models, antibiotics=list(plan)))
        selector.main(plan)
        stage = 'training'
        save(OUT / 'pipeline_status.json', dict(status='running', stage=stage, planned_models=n_models))
        train(plan, False)
        save(OUT / 'pipeline_status.json', dict(status='complete', selections=n_selections, models=n_models,
                                                 seconds=time.monotonic() - started))
    except Exception as error:
        save(OUT / 'pipeline_status.json', dict(status='failed', stage=stage, error=repr(error)))
        raise


if __name__ == '__main__':
    main()
