"""Paired Meropenem genomic/STRING fusion pilot; historical derived labels only."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .train_string_rs_exploratory import GeneGNN, load_inputs, metrics, balanced_logloss, save, sha
else:
    from train_string_rs_exploratory import GeneGNN, load_inputs, metrics, balanced_logloss, save, sha

ROOT = Path(__file__).resolve().parents[1]


def normalized_adjacency(raw):
    """GCNConv default: unweighted edges, added self loops, symmetric normalization."""
    a = torch.as_tensor(raw != 0, dtype=torch.float32)
    a.fill_diagonal_(1)
    degree = a.sum(1)
    return (a / degree.sqrt()[:, None] / degree.sqrt()[None, :]).to_sparse().coalesce()


class GCN(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adjacency):
        return torch.sparse.mm(adjacency, x @ self.weight) + self.bias


class LowRankFusion(nn.Module):
    def __init__(self, width, output, rank=4):
        super().__init__()
        self.first = nn.Parameter(torch.empty(rank, width + 1, output))
        self.second = nn.Parameter(torch.empty(rank, width + 1, output))
        self.weights = nn.Parameter(torch.empty(1, rank))
        self.bias = nn.Parameter(torch.zeros(1, output))
        for p in [self.first, self.second, self.weights]:
            nn.init.xavier_normal_(p)

    def forward(self, a, b):
        one = torch.ones(len(a), 1, device=a.device)
        product = (torch.cat([one, a], 1) @ self.first) * (torch.cat([one, b], 1) @ self.second)
        return (self.weights @ product.permute(1, 0, 2)).squeeze(1) + self.bias


class Genomic(nn.Module):
    """Original two GCN branches (128 wide, dropout .5), rank-4 fusion."""
    def __init__(self, features, output=1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.ModuleList([GCN(features, 128), nn.LayerNorm(128), GCN(128, 128), nn.LayerNorm(128)])
            for _ in range(2)])
        self.dropout = nn.Dropout(.5)
        self.fusion = LowRankFusion(128, output)

    def forward(self, x, graphs):
        embeddings = []
        for layers, adjacency in zip(self.branches, graphs):
            h = x
            for conv, norm in [(layers[0], layers[1]), (layers[2], layers[3])]:
                h = self.dropout(torch.relu(norm(conv(h, adjacency))))
            embeddings.append(h)
        return self.fusion(*embeddings)


class Combined(nn.Module):
    def __init__(self, unitigs, genes, adjacency):
        super().__init__()
        self.genomic = Genomic(unitigs, 32)
        self.string = GeneGNN(genes, adjacency)
        self.string.head = nn.Identity()
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))

    def forward(self, unitigs, graphs, gene_features, indices):
        genome = self.genomic(unitigs, graphs)[indices]
        protein = self.string(gene_features)
        return self.head(torch.cat([genome, protein], 1)).flatten()


@torch.no_grad()
def predict(model, name, unitigs, graphs, genes, indices, device):
    model.eval()
    if name == 'genomic_gnn':
        return model(unitigs, graphs).flatten()[indices].sigmoid().cpu().numpy()
    result = []
    for block in torch.as_tensor(indices).split(32):
        result.append(model(unitigs, graphs, genes[block].to(device), block.to(device)).sigmoid().cpu().numpy())
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/combined_rs_meropenem_pilot')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('GPU expected for this timing pilot')
    # Check native GCN against an independent dense equation, including gradients.
    trial = GCN(3, 2)
    adj = normalized_adjacency(np.array([[0, 1], [1, 0]]))
    tx = torch.randn(2, 3, requires_grad=True)
    torch.testing.assert_close(trial(tx, adj), adj.to_dense() @ tx @ trial.weight + trial.bias)
    trial(tx, adj).sum().backward()
    assert tx.grad is not None and torch.isfinite(tx.grad).all()
    print('Loading verified STRING and genomic inputs', flush=True)
    all_ids, all_genes, gene_adj = load_inputs(device)
    labels_path = ROOT / 'data/labels_Meropenem.csv'
    labels = pd.read_csv(labels_path, dtype={'id': str})
    ids = labels.id.tolist()
    assert not labels.id.duplicated().any()
    lookup = {s: i for i, s in enumerate(ids)}
    gene_lookup = {s: i for i, s in enumerate(all_ids)}
    genes = all_genes[[gene_lookup[s] for s in ids]]
    unitig_paths = [ROOT / 'data/node_features_Meropenem' / (s + '.pt') for s in ids]
    unitigs = torch.stack([torch.load(p, weights_only=True).float().flatten() for p in unitig_paths]).to(device)
    assert torch.isfinite(unitigs).all() and unitigs.std() > 0
    graphs, graph_details = [], []
    for filename in ['snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv']:
        path = ROOT / 'data/edge_matrices' / filename
        frame = pd.read_csv(path, index_col=0, dtype=str)
        frame.index = frame.index.astype(str)
        raw = frame.loc[ids, ids].to_numpy(dtype=np.float32)
        assert np.isin(raw, [0, 1]).all() and np.array_equal(raw, raw.T)
        graphs.append(normalized_adjacency(raw).to(device))
        graph_details.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path), undirected_edges=int(np.triu(raw, 1).sum())))
    split_path = ROOT / 'experiments/string_rs_exploratory/Meropenem/split.json'
    split = json.loads(split_path.read_text())
    train, val, test = [np.array([lookup[s] for s in split[k]]) for k in ['train', 'validation', 'test']]
    assert set(split['train']).isdisjoint(split['test']) and set(split['validation']).isdisjoint(split['test'])
    assert set(split['train']).isdisjoint(split['validation'])
    assert set(sum(split.values(), [])) == set(ids)
    y = labels['Meropenem'].to_numpy(dtype=np.float32)
    assert np.isin(y, [0, 1]).all()
    ratio = float((y[train] == 0).sum() / (y[train] == 1).sum())
    truth = torch.from_numpy(y).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    settings = dict(antibiotic='Meropenem', device=torch.cuda.get_device_name(), seed=222,
        protocol='Same single 80/10/10 split as STRING exploratory experiment',
        train_n=len(train), validation_n=len(val), test_n=len(test), unitig_features=unitigs.shape[1],
        gene_nodes=genes.shape[1], graphs=graph_details, epochs=2 if args.smoke else args.epochs,
        patience=15, batch_size=32, optimizer='Adam lr=.001 weight_decay=.0001; gradient clip=5',
        genomic_architecture='Two GCN layers per SNP/FCGR branch, width128, dropout .5, LMF rank4',
        combined_architecture='Genomic LMF output32 + STRING pooled32 -> LayerNorm/MLP -> one logit; jointly trained from scratch',
        native_gcn='Plain PyTorch implementation of unweighted GCNConv symmetric normalization with self loops; dense equation checked',
        selection='Validation class-weighted log loss; threshold fixed at >.5', positive_weight=ratio,
        label_source='Predicted MIC > 2; clinical provenance unverified',
        limitations=['One split only; no clinical validation.', 'Existing unitig selection precedes splitting; possible feature-selection leakage.',
            'Transductive isolate graphs include held-out features, but only training labels enter optimization.',
            'Current separate AMR/virulence features are not included.',
            'Genomic architecture retained, but optimizer/early stopping differ from historical training.'],
        script_sha256=sha(__file__), label_sha256=sha(labels_path), split_sha256=sha(split_path),
        string_receipt_sha256=sha(ROOT / 'experiments/gene_string_full/context/complete.json'),
        unitig_sha256={p.name: sha(p) for p in unitig_paths}, smoke=args.smoke)
    save(out / 'manifest.json', settings)
    save(out / 'split.json', split)
    print(json.dumps({k: settings[k] for k in ['device', 'train_n', 'validation_n', 'test_n', 'unitig_features', 'gene_nodes']}), flush=True)
    records, timing = [], []
    for name in ['genomic_gnn', 'combined_gnn']:
        random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222)
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        model = (Genomic(unitigs.shape[1]) if name == 'genomic_gnn' else Combined(unitigs.shape[1], genes.shape[1], gene_adj)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
        best, best_epoch, state, stale, history = float('inf'), 0, None, 0, []
        for epoch in range(1, settings['epochs'] + 1):
            model.train()
            total = 0
            blocks = [torch.as_tensor(train)] if name == 'genomic_gnn' else torch.as_tensor(np.random.permutation(train)).split(32)
            for block in blocks:
                optimizer.zero_grad(set_to_none=True)
                block_gpu = block.to(device)
                logits = model(unitigs, graphs).flatten()[block_gpu] if name == 'genomic_gnn' else model(unitigs, graphs, genes[block].to(device), block_gpu)
                loss = criterion(logits, truth[block_gpu])
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                total += loss.item() * len(block)
            vp = predict(model, name, unitigs, graphs, genes, val, device)
            vl = balanced_logloss(y[val], vp, ratio)
            history.append(dict(epoch=epoch, train_loss=total / len(train), validation_weighted_logloss=vl, seconds=time.monotonic() - tick))
            if vl < best - .00001:
                best, best_epoch, stale = vl, epoch, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(state, out / (name + '_best.pt'))
            else:
                stale += 1
            save(out / (name + '_history.json'), history)
            save(out / 'progress.json', dict(model=name, epoch=epoch, best_epoch=best_epoch, elapsed_seconds=time.monotonic() - started))
            if epoch == 1 or epoch % 5 == 0:
                print(name, 'epoch', epoch, 'val_loss', round(vl, 5), 'seconds', round(time.monotonic() - tick), flush=True)
            if stale >= 15:
                break
        model.load_state_dict(torch.load(out / (name + '_best.pt'), weights_only=True, map_location=device))
        reload_loss = balanced_logloss(y[val], predict(model, name, unitigs, graphs, genes, val, device), ratio)
        assert abs(reload_loss - best) < .0001
        timing.append(dict(model=name, epochs=len(history), best_epoch=best_epoch, seconds=time.monotonic() - tick,
            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, parameters=sum(p.numel() for p in model.parameters()), validation_loss=best))
        save(out / 'training_summary.json', timing)
        if not args.smoke:
            p = predict(model, name, unitigs, graphs, genes, test, device)
            records.append(dict(antibiotic='Meropenem', model=name, **metrics(y[test], p)))
            pd.DataFrame(dict(isolate_id=[ids[i] for i in test], derived_label=y[test].astype(int), probability=p)).to_csv(out / (name + '_test_predictions.csv'), index=False)
            pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
            print(json.dumps(records[-1]), flush=True)
        del model, optimizer, state
        torch.cuda.empty_cache()
    if args.smoke:
        save(out / 'SMOKE.json', dict(status='success', test_evaluated=False, checkpoint_reload_verified=True))
        print('Smoke complete; no test evaluation', flush=True)
        return
    prior = json.loads((ROOT / 'experiments/string_rs_exploratory/Meropenem/metrics.json').read_text())
    records.extend(r for r in prior if r['model'] in ['logistic', 'string_gnn'])
    pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
    lines = ['# Meropenem combined genomic + STRING pilot', '',
        'One identical split for all models; historical Predicted MIC-derived labels, not verified clinical AST.', '',
        '| Model | AUROC | AP | Balanced accuracy | R recall | Specificity | R F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| ' + r['model'] + ' | ' + ' | '.join(f'{r[k]:.3f}' for k in ['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_recall', 'specificity', 'resistant_f1']) + ' |')
    lines += ['', 'Logistic and STRING-only results are reused from the completed experiment on the exact same split.',
        'Combined model joins a 32-dimensional genomic LMF embedding with a 32-dimensional STRING embedding and trains both branches jointly.', '', 'Limitations:']
    lines.extend('- ' + s for s in settings['limitations'])
    lines += ['', 'Training measurements:', '```json', json.dumps(timing, indent=2), '```']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    save(out / 'complete.json', dict(status='complete', total_seconds=time.monotonic() - started,
        outputs={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name not in ['complete.json', 'training.log', 'errors.log']}))
    print('COMPLETE', json.dumps(timing), flush=True)


if __name__ == '__main__':
    main()
