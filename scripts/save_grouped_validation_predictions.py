"""Reload grouped checkpoints and save validation predictions for calibration."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import run_lineage_grouped_pilot as pilot
import select_paper_unitigs as selector
from run_lineage_grouped_pilot import PartitionedModel
from run_combined_component_ablations import WithoutString
from train_combined_amr_pilot import Supplemented, prepare_annotations
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_fully_combined_mutations import ANNOT, MATRIX
from train_string_rs_exploratory import ROOT, load_inputs

RUNS = [
    (ROOT / 'experiments/lineage_grouped_pilot', ROOT / 'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'),
    (ROOT / 'experiments/lineage_grouped_remaining_patric', ROOT / 'experiments/patric_remaining_labels_2026-11-13'),
]
MODELS = {'genomic': 'Baseline GNN', 'full_combined': 'Fully combined', 'without_STRING': 'Without STRING'}

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_ids, all_genes, adjacency = load_inputs(device)
    gene_lookup = {ident: i for i, ident in enumerate(all_ids)}
    meta = json.loads((MATRIX / 'matrix.json').read_text())
    lookup = {ident: i for i, ident in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX / 'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    frames = []
    for name in ['snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv']:
        f = pd.read_csv(ROOT / 'data/edge_matrices' / name, dtype=str)
        f = f.set_index(f.columns[0]).astype(np.float32)
        frames.append(f)
    calls = pd.read_csv(ANNOT / 'mutation_calls.tsv', sep='\t', dtype=str, keep_default_na=False)
    calls = calls.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    for run_root, labels_dir in RUNS:
        plan = json.loads((run_root / 'split_plan.json').read_text())
        selection_root = run_root / 'selection'
        for fold, drug_map in enumerate(zip(*[plan[d] for d in plan]), 1):
            for drug, split in zip(plan, drug_map):
                ids = sum((split[k] for k in pilot.PARTITIONS), [])
                edges = np.cumsum([0] + [len(split[k]) for k in pilot.PARTITIONS])
                boundaries = list(zip(edges[:-1], edges[1:]))
                parts = [np.arange(lo, hi) for lo, hi in boundaries]
                selection = selection_root / f'split_{fold:02d}' / drug
                rows = pd.read_csv(selection / 'selected_unitigs.tsv', sep='\t').variant.to_numpy(dtype=np.int64)
                cols = np.array([lookup[s] for s in ids])
                bits = (packed[rows[:, None], cols[None, :] // 8] >> (cols[None, :] % 8)) & 1
                unitigs = torch.tensor(bits.T.copy(), device=device, dtype=torch.float32)
                graph_sets = [[normalized_adjacency(f.loc[split[k], split[k]].to_numpy()).to(device)
                               for f in frames] for k in pilot.PARTITIONS]
                genes = all_genes[[gene_lookup[s] for s in ids]].to(device)
                label_path = labels_dir / f'labels_{drug}_patric_laboratory.csv'
                if not label_path.exists():
                    label_path = labels_dir / f'labels_{drug}_bvbrc_laboratory.csv'
                y = pd.read_csv(label_path, dtype={'id': str}).set_index('id').loc[ids, drug].to_numpy(dtype=np.float32)
                shared = run_root / 'models' / f'fold_{fold:02d}' / drug
                extra, _, _, _ = prepare_annotations(ids, split, shared)
                symbols = sorted(set().union(*(calls.get(s, set()) for s in split['train'])))
                mutation = np.array([[g in calls.get(s, set()) for g in symbols] for s in ids], dtype=np.float32)
                extra = torch.cat([extra, torch.from_numpy(mutation)], dim=1).to(device)
                for model_dir, model_label in MODELS.items():
                    folder = shared / model_dir
                    checkpoint = folder / 'combined_amr_virulence_best.pt'
                    if not checkpoint.exists() or (folder / 'validation_predictions.csv').exists():
                        continue
                    if model_dir == 'genomic':
                        architecture = Genomic
                        genomic_only = True
                    elif model_dir == 'without_STRING':
                        architecture = WithoutString
                        genomic_only = False
                    else:
                        architecture = Supplemented
                        genomic_only = False
                    model = PartitionedModel(architecture(unitigs.shape[1], genes.shape[1], adjacency, extra.shape[1])
                                             if not genomic_only else architecture(unitigs.shape[1]),
                                             boundaries, graph_sets, genomic_only).to(device)
                    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        def infer(indices):
                            index = torch.as_tensor(indices, device=device)
                            return model(unitigs, None, genes[index], index, extra[index]).sigmoid().detach().cpu().numpy()
                        val_p = infer(parts[1])
                        test_p = infer(parts[2])
                    pd.DataFrame({'isolate_id': split['validation'], 'laboratory_label': y[parts[1]].astype(int),
                                  'probability': val_p}).to_csv(folder / 'validation_predictions.csv', index=False)
                    # Confirm the reloaded checkpoint reproduces the saved test predictions.
                    old = pd.read_csv(folder / 'test_predictions.csv')
                    assert np.allclose(test_p, old.probability.to_numpy(), atol=1e-5)
                    del model
                    torch.cuda.empty_cache()
                del unitigs, genes, extra
    print('validation predictions saved')

if __name__ == '__main__':
    main()
