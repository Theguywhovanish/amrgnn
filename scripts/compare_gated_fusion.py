"""Exploratory paired comparison on existing personal ceftriaxone inputs.

This deliberately preserves existing labels, selected features and transductive
graphs. It is not an independent validation of the feature-selection pipeline.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from omegaconf import OmegaConf
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from models import GNNModel
from utils import create_graph_dataset


class GatedFusion(nn.Module):
    """Per-isolate convex weighting of the two graph embeddings."""
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Linear(2 * width, 2)
        self.head = nn.Linear(width, 1)

    def forward(self, first, second):
        weights = self.gate(torch.cat([first, second], dim=-1)).softmax(-1)
        return self.head(weights[:, :1] * first + weights[:, 1:] * second)


def metrics(y, probabilities):
    predicted = probabilities >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(y, probabilities),
                resistant_average_precision=average_precision_score(y, probabilities),
                balanced_accuracy=balanced_accuracy_score(y, predicted),
                mcc=matthews_corrcoef(y, predicted),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[222, 333, 444])
    parser.add_argument('--dataset', choices=['personal', 'paper'], default='personal')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    out = ROOT / (args.output or ('experiments/paper_gated_vancomycin' if args.dataset == 'paper' else 'experiments/personal_gated_ceftriaxone'))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    cfg = OmegaConf.load(ROOT / 'conf/config.yaml')
    cfg.data.input_dir = str(ROOT / 'data/node_features')
    cfg.data.labels = str(ROOT / 'data/labels.csv')
    cfg.data.id_root_dir = str(ROOT / 'data/splits')
    cfg.data.antimicrobial = 'Ceftriaxone'
    cfg.data.run_id = 0
    cfg.adj_matrix.file_path_1 = str(ROOT / 'data/edge_matrices/snps_adj_matrix_573.csv')
    cfg.adj_matrix.file_path_2 = str(ROOT / 'data/edge_matrices/fcgr_adj_matrix_573.csv')
    if args.dataset == 'paper':
        cfg.data.input_dir = str(ROOT / 'data/extracted_unitigs')
        cfg.data.labels = str(ROOT / 'data/ast_labels.csv')
        cfg.data.antimicrobial = 'vancomycin'
        for field, filename in [('whole_ids', 'whole'), ('train_ids', 'train'),
                                ('val_ids', 'val'), ('test_ids', 'predict'),
                                ('predict_ids', 'predict')]:
            cfg.data[field] = str(ROOT / f'data/{filename}.ids')
        cfg.adj_matrix.file_path_1 = str(ROOT / 'data/snps_adj_matrix.csv')
        cfg.adj_matrix.file_path_2 = str(ROOT / 'data/fcgr_adj_matrix.csv')
    graph, a, b = create_graph_dataset(cfg)
    assert list(a.index) == list(a.columns) == list(b.index) == list(b.columns)
    masks = [graph.train_mask, graph.val_mask, graph.test_mask]
    assert all(m.any() and torch.unique(graph.y[m]).numel() == 2 for m in masks)
    assert all(not (masks[i] & masks[j]).any() for i in range(3) for j in range(i))
    assert torch.stack(masks).any(0).all()
    assert torch.isfinite(graph.x).all() and graph.x.std() > 0
    split = {name: {'n': int(mask.sum()), 'resistant': int(graph.y[mask].sum())}
             for name, mask in zip(['train', 'validation', 'test'], masks)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ids = np.asarray(graph.isolate_codes)[graph.test_mask.numpy()]
    graph = graph.to(device)
    y = graph.y.float()
    train_y = y[graph.train_mask]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(train_y == 0).sum() / (train_y == 1).sum())
    metadata = dict(split=split, device=str(device), torch=torch.__version__,
                    feature_shape=list(graph.x.shape), epochs=args.epochs, seeds=args.seeds,
                    limitations=['Existing Predicted MIC-derived labels; clinical provenance unverified.',
                                 'Existing feature selection precedes splitting; possible selection leakage.',
                                 'Transductive graph includes held-out node features.',
                                 'Three initialization seeds on one fixed split are not independent cohorts.'])
    metadata['dataset'] = args.dataset
    metadata['antimicrobial'] = cfg.data.antimicrobial
    if args.dataset == 'paper':
        metadata['limitations'][:2] = [
            'Uses bundled paper labels, selected features and supplied split; preprocessing provenance not revalidated.',
            'Comparison uses current repository implementation, not an exact reproduction of published scores.']
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    OmegaConf.save(cfg, out / 'config.yaml')
    print(json.dumps(metadata), flush=True)
    results = []
    for seed in args.seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        base = GNNModel(cfg, graph.x.shape[-1])
        gated = copy.deepcopy(base)
        gated.middle_layers = GatedFusion(cfg.gnn.c_hidden)
        for name, model in [('baseline_lmf', base), ('gated', gated)]:
            torch.manual_seed(seed)
            model = model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [50, 100], gamma=0.1)
            best_loss, best_epoch, state = float('inf'), 0, None
            for epoch in range(1, args.epochs + 1):
                model.train(); optimizer.zero_grad()
                logits = model(graph.x, graph.edge_index_1, graph.edge_index_2)
                loss = loss_fn(logits[graph.train_mask], y[graph.train_mask])
                assert torch.isfinite(loss), 'Non-finite training loss'
                loss.backward(); optimizer.step(); scheduler.step()
                model.eval()
                with torch.no_grad():
                    logits = model(graph.x, graph.edge_index_1, graph.edge_index_2)
                    val_loss = loss_fn(logits[graph.val_mask], y[graph.val_mask]).item()
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch % 50 == 0:
                    print(f'{name} seed={seed} epoch={epoch} best_val_loss={best_loss:.4f}', flush=True)
            model.load_state_dict(state); model.eval()
            with torch.no_grad():
                p = model(graph.x, graph.edge_index_1, graph.edge_index_2).sigmoid()[graph.test_mask].flatten().cpu().numpy()
            truth = y[graph.test_mask].flatten().cpu().numpy()
            record = dict(model=name, seed=seed, best_epoch=best_epoch,
                          best_validation_loss=best_loss, **metrics(truth, p))
            results.append(record)
            torch.save(state, out / f'{name}_{seed}.pt')
            pd.DataFrame(dict(id=ids, y_true=truth, probability=p)).to_csv(out / f'{name}_{seed}_predictions.csv', index=False)
            pd.DataFrame(results).to_csv(out / 'results.csv', index=False)
            print(json.dumps(record), flush=True)
    summary = pd.DataFrame(results).groupby('model')[['auroc', 'resistant_average_precision', 'balanced_accuracy', 'mcc', 'sensitivity', 'specificity']].agg(['mean', 'std'])
    summary.to_csv(out / 'summary.csv')
    (out / 'report.md').write_text(f'# Exploratory {cfg.data.antimicrobial} fusion comparison\n\n' +
        summary.to_string() + '\n\nLimitations:\n' + '\n'.join('- ' + s for s in metadata['limitations']))
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
