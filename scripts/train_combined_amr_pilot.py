"""Meropenem: add train-vocabulary AMR/virulence features with a matched zero-input control."""
import argparse
import collections
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .train_combined_rs_pilot import Combined, normalized_adjacency
    from .train_string_rs_exploratory import load_inputs, metrics, balanced_logloss, save, sha
else:
    from train_combined_rs_pilot import Combined, normalized_adjacency
    from train_string_rs_exploratory import load_inputs, metrics, balanced_logloss, save, sha

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'experiments/combined_rs_meropenem_pilot'


def accepted(row):
    return (row['call_type'] == 'gene' and row['status'] == 'detected_integrity_unverified'
            and row['category'] in ['AMR', 'VIRULENCE'] and bool(row['canonical_gene_id']))


def fit_vocabulary(calls, train_ids):
    return sorted(set().union(*(calls[s] for s in train_ids)))


def encode(calls, ids, vocabulary):
    return np.array([[float(g in calls[s]) for g in vocabulary] for s in ids], dtype=np.float32)


def prepare_annotations(ids, split, out):
    source = ROOT / 'experiments/gene_string_full/processing_status.tsv'
    status = pd.read_csv(source, sep='\t', dtype=str, keep_default_na=False)
    if status.isolate_id.duplicated().any():
        raise RuntimeError('Duplicate annotation status IDs')
    lookup = status.set_index('isolate_id')
    calls, annotation_hashes, descriptions = {}, {}, collections.defaultdict(lambda: collections.defaultdict(set))
    # Inspect all calls to encode held-out samples, but fit vocabulary only below on TRAIN IDs.
    for ident in ids:
        row = lookup.loc[ident]
        if row['status'] != 'success':
            raise RuntimeError('Annotation did not succeed: ' + ident)
        folder = Path(row['folder'].replace('\\', '/'))
        if folder.as_posix().startswith('/work/'):
            folder = Path(folder.as_posix()[6:])
        path = ROOT / folder / 'gene_calls.tsv'
        annotation_hashes[str(path.relative_to(ROOT))] = sha(path)
        with path.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        if any(r['isolate_id'] != ident for r in rows):
            raise RuntimeError('Gene-call isolate mismatch')
        calls[ident] = {r['canonical_gene_id'] for r in rows if accepted(r)}
        if ident in set(split['train']):
            for r in rows:
                if accepted(r):
                    for field in ['gene_symbol', 'category', 'database', 'database_accession']:
                        descriptions[r['canonical_gene_id']][field].add(r[field])
    vocabulary = fit_vocabulary(calls, split['train'])
    if not vocabulary:
        raise RuntimeError('Empty train-only annotation vocabulary')
    assert set(vocabulary) == set().union(*(calls[s] for s in split['train']))
    # A held-out-only gene must never introduce a feature column.
    toy = {'train': {'a'}, 'heldout': {'a', 'heldout_only'}}
    assert fit_vocabulary(toy, ['train']) == ['a']
    assert encode(toy, ['train', 'heldout'], ['a']).tolist() == [[1.], [1.]]
    matrix = encode(calls, ids, vocabulary)
    assert np.isin(matrix, [0, 1]).all()
    pd.DataFrame(matrix.astype(np.uint8), index=pd.Index(ids, name='isolate_id'), columns=vocabulary).to_csv(out / 'amr_virulence_presence.tsv', sep='\t')
    entries = []
    for g in vocabulary:
        entries.append(dict(canonical_gene_id=g, **{k: ';'.join(sorted(descriptions[g][k])) for k in ['gene_symbol', 'category', 'database', 'database_accession']},
            training_isolates_present=sum(g in calls[s] for s in split['train'])))
    pd.DataFrame(entries).to_csv(out / 'vocabulary.tsv', sep='\t', index=False)
    vset = set(vocabulary)
    qc = dict(vocabulary_source='training isolates only; no phenotype selection', features=len(vocabulary),
        amr_features=sum('AMR' in descriptions[g]['category'] for g in vocabulary),
        virulence_features=sum('VIRULENCE' in descriptions[g]['category'] for g in vocabulary),
        ignored_categories=['STRESS', 'other'], excluded_calls=['mutation', 'partial_or_disrupted', 'unresolved'],
        absence_definition='No accepted detected gene call; not proof of biological absence',
        split_summary={k: dict(isolates=len(part), unique_out_of_vocabulary_genes=len(set().union(*(calls[s] for s in part)) - vset),
            isolates_with_out_of_vocabulary_genes=sum(bool(calls[s] - vset) for s in part),
            mean_detected_in_vocabulary=float(np.mean([len(calls[s] & vset) for s in part]))) for k, part in split.items()})
    save(out / 'feature_qc.json', qc)
    return torch.from_numpy(matrix), vocabulary, annotation_hashes, qc


class Supplemented(Combined):
    def __init__(self, unitigs, genes, adjacency, extra):
        super().__init__(unitigs, genes, adjacency)
        self.amr = nn.Sequential(nn.Linear(extra, 32, bias=False), nn.ReLU(), nn.Dropout(.3))
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))

    def forward(self, unitigs, graphs, gene_features, indices, extra):
        genome = self.genomic(unitigs, graphs)[indices]
        protein = self.string(gene_features)
        supplement = self.amr(extra)
        return self.head(torch.cat([genome, protein, supplement], 1)).flatten()


@torch.no_grad()
def predict(model, unitigs, graphs, genes, extra, indices, device):
    model.eval()
    return np.concatenate([model(unitigs, graphs, genes[b].to(device), b.to(device), extra[b].to(device)).sigmoid().cpu().numpy()
                           for b in torch.as_tensor(indices).split(32)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/combined_amr_meropenem_pilot')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('GPU required for this pilot')
    proof = json.loads((PREVIOUS / 'complete.json').read_text())
    assert all(sha(PREVIOUS / k) == v for k, v in proof['outputs'].items()), 'Previous experiment changed'
    previous = json.loads((PREVIOUS / 'manifest.json').read_text())
    labels_path = ROOT / 'data/labels_Meropenem.csv'
    assert sha(labels_path) == previous['label_sha256']
    labels = pd.read_csv(labels_path, dtype={'id': str})
    ids = labels.id.tolist()
    assert not labels.id.duplicated().any()
    lookup = {s: i for i, s in enumerate(ids)}
    split = json.loads((PREVIOUS / 'split.json').read_text())
    train, val, test = [np.array([lookup[s] for s in split[k]]) for k in ['train', 'validation', 'test']]
    assert len(set(sum(split.values(), []))) == len(ids) == sum(map(len, split.values()))
    assert set(sum(split.values(), [])) == set(ids)
    save(out / 'split.json', split)
    print('Preparing training-only AMR/virulence vocabulary', flush=True)
    extra, vocabulary, annotation_hashes, qc = prepare_annotations(ids, split, out)
    print(json.dumps(qc), flush=True)
    print('Loading verified STRING/unitig/SNP/FCGR inputs', flush=True)
    all_ids, all_genes, adjacency = load_inputs(device)
    gene_lookup = {s: i for i, s in enumerate(all_ids)}
    genes = all_genes[[gene_lookup[s] for s in ids]]
    for filename, checksum in previous['unitig_sha256'].items():
        assert sha(ROOT / 'data/node_features_Meropenem' / filename) == checksum
    unitigs = torch.stack([torch.load(ROOT / 'data/node_features_Meropenem' / (s + '.pt'), weights_only=True).float().flatten() for s in ids]).to(device)
    graphs = []
    for item in previous['graphs']:
        path = ROOT / item['path']
        assert sha(path) == item['sha256']
        frame = pd.read_csv(path, index_col=0, dtype=str)
        frame.index = frame.index.astype(str)
        graphs.append(normalized_adjacency(frame.loc[ids, ids].to_numpy(dtype=np.float32)).to(device))
    y = labels.Meropenem.to_numpy(dtype=np.float32)
    assert np.isin(y, [0, 1]).all()
    truth = torch.from_numpy(y).to(device)
    ratio = float((y[train] == 0).sum() / (y[train] == 1).sum())
    settings = dict(antibiotic='Meropenem', seed=222, device=torch.cuda.get_device_name(),
        protocol='Same single 1328/166/166 split as previous Meropenem experiments',
        architecture='Genomic32 + STRING32 + AMR/virulence32 -> LayerNorm96 -> Linear32/ReLU/dropout.3/Linear1',
        control='Identical architecture/initialization/random seed, AMR/virulence input forced to zero',
        features=len(vocabulary), gene_nodes=genes.shape[1], unitig_features=unitigs.shape[1],
        epochs=2 if args.smoke else 100, patience=15, batch_size=32, positive_weight=ratio,
        optimizer='Adam lr=.001 weight_decay=.0001; gradient clip5',
        checkpoint_selection='Validation class-weighted log loss', threshold=.5,
        label_source='Historical Predicted MIC > 2, not verified clinical AST',
        vocabulary_rule='Canonical database accession union in TRAIN isolates only; retained AMR/VIRULENCE gene calls with detected_integrity_unverified status',
        previous_manifest_sha256=sha(PREVIOUS / 'manifest.json'), previous_complete_sha256=sha(PREVIOUS / 'complete.json'),
        annotation_checksums=annotation_hashes, script_sha256=sha(__file__), smoke=args.smoke,
        limitations=['One split and one initialization; exploratory comparison after prior test results were viewed.',
            'MIC-derived labels have unverified clinical provenance.',
            'Existing unitig selection precedes splitting; possible selection leakage.',
            'Transductive isolate graphs include held-out features, not held-out training labels.',
            'Presence features omit mutation calls, copy number, expression and partial/disrupted detections.',
            'The 96-input head differs from the earlier 64-input combined model; use matched_zero_control to assess feature contribution.'])
    save(out / 'manifest.json', settings)
    timing, records = [], []
    initial_hash = None
    for name in ['matched_zero_control', 'combined_amr_virulence']:
        random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222)
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        model = Supplemented(unitigs.shape[1], genes.shape[1], adjacency, len(vocabulary)).to(device)
        initial = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        if initial_hash is not None:
            assert initial_hash == initial, 'Matched initial parameters differ'
        initial_hash = initial
        current_extra = extra if name == 'combined_amr_virulence' else torch.zeros_like(extra)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
        history, best, best_epoch, stale = [], float('inf'), 0, 0
        for epoch in range(1, settings['epochs'] + 1):
            model.train()
            total = 0
            for block in torch.as_tensor(np.random.permutation(train)).split(32):
                optimizer.zero_grad(set_to_none=True)
                logits = model(unitigs, graphs, genes[block].to(device), block.to(device), current_extra[block].to(device))
                loss = loss_fn(logits, truth[block.to(device)])
                assert torch.isfinite(loss), 'Non-finite training loss'
                loss.backward()
                if args.smoke and epoch == 1 and name == 'combined_amr_virulence':
                    assert model.amr[0].weight.grad.abs().sum() > 0, 'Supplement branch receives no gradient'
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                total += loss.item() * len(block)
            vp = predict(model, unitigs, graphs, genes, current_extra, val, device)
            vl = balanced_logloss(y[val], vp, ratio)
            history.append(dict(epoch=epoch, train_loss=total / len(train), validation_weighted_logloss=vl, seconds=time.monotonic() - tick))
            if vl < best - .00001:
                best, best_epoch, stale = vl, epoch, 0
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out / (name + '_best.pt'))
            else:
                stale += 1
            save(out / (name + '_history.json'), history)
            save(out / 'progress.json', dict(model=name, epoch=epoch, best_epoch=best_epoch, total_seconds=time.monotonic() - started))
            if epoch == 1 or epoch % 5 == 0:
                print(name, 'epoch', epoch, 'val_loss', round(vl, 5), 'seconds', round(time.monotonic() - tick), flush=True)
            if stale >= 15:
                break
        model.load_state_dict(torch.load(out / (name + '_best.pt'), weights_only=True, map_location=device))
        checked = balanced_logloss(y[val], predict(model, unitigs, graphs, genes, current_extra, val, device), ratio)
        assert abs(checked - best) < .0001
        timing.append(dict(model=name, epochs=len(history), best_epoch=best_epoch, seconds=time.monotonic() - tick,
            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, validation_loss=best,
            initial_parameter_sha256=initial, parameters=sum(p.numel() for p in model.parameters())))
        save(out / 'training_summary.json', timing)
        if not args.smoke:
            probs = predict(model, unitigs, graphs, genes, current_extra, test, device)
            records.append(dict(antibiotic='Meropenem', model=name, **metrics(y[test], probs)))
            pd.DataFrame(dict(isolate_id=[ids[i] for i in test], derived_label=y[test].astype(int), probability=probs)).to_csv(out / (name + '_test_predictions.csv'), index=False)
            pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
            print(json.dumps(records[-1]), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()
    if args.smoke:
        save(out / 'SMOKE.json', dict(status='success', test_evaluated=False, vocabulary_train_only=True,
            matched_initialization=True, supplementary_gradient_checked=True, checkpoint_reload_verified=True))
        print('Smoke passed; no test evaluation', flush=True)
        return
    prior = pd.read_csv(PREVIOUS / 'metrics.csv').to_dict('records')
    records += prior
    pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
    lines = ['# Meropenem AMR/virulence supplement pilot', '',
        'Same single split as previous experiments; exploratory Predicted MIC-derived labels.',
        f'Train-only vocabulary: {len(vocabulary)} canonical accession features. Binary presence enters a separate learned 32-dimensional branch.',
        'The matched control has identical architecture and initial weights, with supplementary inputs forced to zero.', '',
        '| Model | AUROC | AP | Balanced accuracy | R recall | Specificity | R F1 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| ' + r['model'] + ' | ' + ' | '.join(f'{r[k]:.3f}' for k in ['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_recall', 'specificity', 'resistant_f1']) + ' |')
    lines += ['', 'Earlier genomic/combined/STRING/logistic scores are reused from verified completed runs, not retrained here.', '', 'Limitations:']
    lines += ['- ' + s for s in settings['limitations']]
    lines += ['', 'Feature QC:', '```json', json.dumps(qc, indent=2), '```', '', 'Training measurements:', '```json', json.dumps(timing, indent=2), '```']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    save(out / 'complete.json', dict(status='complete', total_seconds=time.monotonic() - started,
        outputs={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != 'complete.json'}))
    print('COMPLETE', json.dumps(timing), flush=True)


if __name__ == '__main__':
    main()
