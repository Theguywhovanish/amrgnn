"""Extend the Meropenem single-split comparison to the other five antibiotics.

Existing STRING/logistic and Meropenem results are verified and reused. New
models use each drug's exact existing split; all AMR vocabularies are train-only.
"""
import argparse
import os
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_combined_rs_pilot import Genomic, Combined, normalized_adjacency
from train_combined_amr_pilot import Supplemented, prepare_annotations
from train_joint_smiles import SmilesEncoder
from train_string_rs_exploratory import load_inputs, metrics, balanced_logloss, save, sha, DRUGS

ROOT = Path(__file__).resolve().parents[1]
STRING = ROOT / 'experiments/string_rs_exploratory'
MODELS = ['genomic_gnn', 'combined_gnn', 'matched_zero_control', 'combined_amr_virulence', 'string_gnn', 'logistic']
ESM_SMILES_TOKENS = None
class CombinedEsm(nn.Module):
    def __init__(self, unitigs, extra_dim, protein_dim):
        super().__init__()
        self.genomic = Genomic(unitigs, 32)
        self.amr = nn.Sequential(nn.Linear(extra_dim, 32), nn.ReLU(), nn.Dropout(.2))
        self.protein = nn.Sequential(nn.LayerNorm(protein_dim), nn.Linear(protein_dim, 32), nn.ReLU(), nn.Dropout(.2))
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 1))
    def forward(self, unitigs, graphs, protein, indices, extra):
        z = torch.cat([self.genomic(unitigs, graphs)[indices], self.amr(extra), self.protein(protein[indices])], 1)
        return self.head(z).flatten()

class CombinedEsmSmiles(CombinedEsm):
    def __init__(self, unitigs, extra_dim, protein_dim, vocab, tokens):
        super().__init__(unitigs, extra_dim, protein_dim)
        self.smiles=SmilesEncoder(vocab,32); self.register_buffer('tokens',torch.as_tensor(tokens,dtype=torch.long))
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32),nn.ReLU(),nn.Dropout(.25),nn.Linear(32,1))
    def forward(self, unitigs, graphs, protein, indices, extra):
        drug=self.smiles(self.tokens.unsqueeze(0).expand(len(indices),-1))
        z=torch.cat([self.genomic(unitigs,graphs)[indices],self.amr(extra),self.protein(protein[indices]),drug],1)
        return self.head(z).flatten()
# Opt-in for diagnostic reruns; historical experiments retain the original
# BCEWithLogitsLoss(pos_weight=...) behavior unless this is set by a runner.
BALANCED_LOSS = False


def verify(folder):
    proof = json.loads((folder / 'complete.json').read_text())
    assert all(sha(folder / key) == value for key, value in proof['outputs'].items()), str(folder)
    return proof


@torch.no_grad()
def predict(model, name, unitigs, graphs, genes, extra, indices, device, protein=None):
    model.eval()
    if name == 'genomic_gnn':
        return model(unitigs, graphs).flatten()[indices].sigmoid().cpu().numpy()
    if name == 'combined_amr_esm2_smiles':
        return model(unitigs, graphs, protein, torch.as_tensor(indices, device=device), extra[torch.as_tensor(indices, device=device)]).sigmoid().cpu().numpy()
    if name == 'combined_amr_esm2':
        return model(unitigs, graphs, protein, torch.as_tensor(indices, device=device), extra[torch.as_tensor(indices, device=device)]).sigmoid().cpu().numpy()
    outputs = []
    for block in torch.as_tensor(indices).split(32):
        args = (unitigs, graphs, genes[block].to(device), block.to(device))
        if name in ['matched_zero_control', 'combined_amr_virulence']:
            logits = model(*args, extra[block].to(device))
        else:
            logits = model(*args)
        outputs.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(outputs)


def train_model(name, drug, folder, unitigs, graphs, genes, adjacency, extra, y, split_positions, device, smoke, progress, protein=None):
    train, val, test = split_positions
    seed=int(os.environ.get('AMR_GNN_SEED','222')); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    if name == 'genomic_gnn':
        model = Genomic(unitigs.shape[1])
    elif name == 'combined_amr_esm2_smiles':
        model = CombinedEsmSmiles(unitigs.shape[1], extra.shape[1], protein.shape[1], ESM_SMILES_TOKENS[0], ESM_SMILES_TOKENS[1])
    elif name == 'combined_amr_esm2':
        model = CombinedEsm(unitigs.shape[1], extra.shape[1], protein.shape[1])
    elif name == 'combined_gnn':
        model = Combined(unitigs.shape[1], genes.shape[1], adjacency)
    else:
        model = Supplemented(unitigs.shape[1], genes.shape[1], adjacency, extra.shape[1])
    model = model.to(device)
    initial = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    current_extra = torch.zeros_like(extra) if name == 'matched_zero_control' else extra
    ratio = float((y[train] == 0).sum() / (y[train] == 1).sum())
    n0, n1 = (y[train] == 0).sum(), (y[train] == 1).sum()
    balanced_w0 = float(len(train) / (2 * n0))
    balanced_w1 = float(len(train) / (2 * n1))
    truth = torch.from_numpy(y).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    best, best_epoch, stale, history = float('inf'), 0, 0, []
    for epoch in range(1, (2 if smoke else int(os.environ.get('AMR_GNN_EPOCHS','100'))) + 1):
        model.train()
        total = 0
        blocks = [torch.as_tensor(train)] if name == 'genomic_gnn' else torch.as_tensor(np.random.permutation(train)).split(32)
        for block in blocks:
            optimizer.zero_grad(set_to_none=True)
            block_gpu = block.to(device)
            if name == 'genomic_gnn':
                logits = model(unitigs, graphs).flatten()[block_gpu]
            elif name in ['combined_amr_esm2','combined_amr_esm2_smiles']:
                logits = model(unitigs, graphs, protein, block_gpu, current_extra[block_gpu].to(device))
            elif name == 'combined_gnn':
                logits = model(unitigs, graphs, genes[block].to(device), block_gpu)
            else:
                logits = model(unitigs, graphs, genes[block].to(device), block_gpu, current_extra[block].to(device))
            if BALANCED_LOSS:
                raw_loss = nn.functional.binary_cross_entropy_with_logits(logits, truth[block_gpu], reduction='none')
                sample_weight = torch.where(truth[block_gpu] == 1, torch.tensor(balanced_w1, device=device), torch.tensor(balanced_w0, device=device))
                loss = (raw_loss * sample_weight).mean()
            else:
                loss = criterion(logits, truth[block_gpu])
            assert torch.isfinite(loss), 'Non-finite training loss'
            loss.backward()
            if smoke and name == 'combined_amr_virulence' and epoch == 1:
                assert model.amr[0].weight.grad.abs().sum() > 0
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item() * len(block)
        vp = predict(model, name, unitigs, graphs, genes, current_extra, val, device, protein)
        if BALANCED_LOSS:
            p = np.clip(vp, 1e-6, 1 - 1e-6)
            raw_val = -(y[val] * np.log(p) + (1 - y[val]) * np.log(1 - p))
            weights_val = np.where(y[val] == 1, balanced_w1, balanced_w0)
            vl = float(np.mean(raw_val * weights_val))
        else:
            vl = balanced_logloss(y[val], vp, ratio)
        history.append(dict(epoch=epoch, train_loss=total / len(train), validation_weighted_logloss=vl, seconds=time.monotonic() - tick))
        if vl < best - .00001:
            best, best_epoch, stale = vl, epoch, 0
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, folder / (name + '_best.pt'))
        else:
            stale += 1
        save(folder / (name + '_history.json'), history)
        save(progress, dict(antibiotic=drug, model=name, epoch=epoch, best_epoch=best_epoch, model_seconds=time.monotonic() - tick))
        if epoch == 1 or epoch % 5 == 0:
            print(drug, name, 'epoch', epoch, 'val_loss', round(vl, 5), 'seconds', round(time.monotonic() - tick), flush=True)
        if stale >= 15:
            break
    model.load_state_dict(torch.load(folder / (name + '_best.pt'), weights_only=True, map_location=device))
    reloaded_p = predict(model, name, unitigs, graphs, genes, current_extra, val, device, protein)
    if BALANCED_LOSS:
        p = np.clip(reloaded_p, 1e-6, 1 - 1e-6)
        raw_reload = -(y[val] * np.log(p) + (1 - y[val]) * np.log(1 - p))
        reloaded = float(np.mean(raw_reload * np.where(y[val] == 1, balanced_w1, balanced_w0)))
    else:
        reloaded = balanced_logloss(y[val], reloaded_p, ratio)
    assert abs(reloaded - best) < .0001, 'Checkpoint validation mismatch'
    measured = dict(antibiotic=drug, model=name, epochs=len(history), best_epoch=best_epoch, seconds=time.monotonic() - tick,
        peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, validation_loss=best,
        initial_parameter_sha256=initial, parameters=sum(p.numel() for p in model.parameters()))
    probs = None if smoke else predict(model, name, unitigs, graphs, genes, current_extra, test, device, protein)
    del model, optimizer
    torch.cuda.empty_cache()
    return measured, probs


def report(out, records, complete=False):
    df = pd.DataFrame(records)
    df.to_csv(out / 'metrics.csv', index=False)
    lines = ['# Six-antibiotic genomic/STRING/AMR comparison', '',
        'One fixed stratified 80/10/10 split per drug, shared by all models within each drug. Historical Predicted MIC-derived R/S labels.',
        'Genomic, combined64, matched zero-input control96, supplemented96, STRING-only, and gene-presence logistic are compared.',
        'STRING/logistic scores and all Meropenem scores are reused from verified completed runs; the other four models are newly trained for each remaining drug.', '',
        '## AUROC', '', df.pivot(index='antibiotic', columns='model', values='auroc').reindex(columns=MODELS).round(3).to_string(), '',
        '## Detailed test metrics', '',
        '| Antibiotic | Model | AUROC | AP | Balanced accuracy | R recall | Specificity | R F1 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| ' + r['antibiotic'] + ' | ' + r['model'] + ' | ' + ' | '.join(f'{r[k]:.3f}' for k in ['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_recall', 'specificity', 'resistant_f1']) + ' |')
    if complete:
        mean = df.groupby('model')[['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_recall', 'specificity', 'resistant_f1']].mean().reindex(MODELS)
        mean.to_csv(out / 'mean_across_antibiotics.csv')
        lines += ['', '## Unweighted means across six antibiotics', '', mean.round(3).to_string(), '',
            'These are averages across drugs, not repeated-split estimates or confidence intervals.']
    lines += ['', '## Limitations', '',
        '- One split and one initialization per drug; exploratory comparisons after earlier test scores were viewed.',
        '- Historical Predicted MIC > 2 labels have unverified clinical provenance.',
        '- Existing unitig feature selection precedes splitting; possible selection leakage.',
        '- Isolate graphs are transductive: held-out features are included; held-out labels never enter training loss.',
        '- Supplement vocabularies use only accepted AMR/VIRULENCE gene calls in TRAIN; mutation calls, expression and copy number are omitted.',
        '- The matched zero-input control shares the supplemented architecture and initialization; compare these to isolate supplementary-input contribution.',
        '- Baseline64 and extended96 use different heads. Genomic optimizer/stopping differs from historical ten-split runs.',
        '- No AMR-only baseline or STRING-edge ablation was run; improved scores alone do not establish that either graph branch is necessary.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='experiments/combined_amr_all_antibiotics')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type == 'cuda', 'GPU expected'
    settings = dict(seed=222, drugs=[d for d in DRUGS if d != 'Meropenem'], models=MODELS,
        epochs=2 if args.smoke else 100, patience=15, batch_size=32,
        optimizer='Adam lr=.001 weight_decay=.0001; gradient clip5',
        selection='Validation class-weighted log loss; test threshold fixed at > .5',
        label_source='Predicted MIC > 2; clinical provenance unverified',
        device=torch.cuda.get_device_name(), torch=torch.__version__, smoke=args.smoke,
        source_hashes={name: sha(ROOT / 'scripts' / name) for name in ['train_combined_antibiotic_comparison.py', 'train_combined_rs_pilot.py', 'train_combined_amr_pilot.py', 'train_string_rs_exploratory.py']})
    if (out / 'manifest.json').exists():
        assert json.loads((out / 'manifest.json').read_text()) == settings, 'Settings changed; use a new output directory'
    save(out / 'manifest.json', settings)
    print('Loading verified shared STRING inputs on', torch.cuda.get_device_name(), flush=True)
    all_ids, all_genes, adjacency = load_inputs(device)
    gene_lookup = {s: i for i, s in enumerate(all_ids)}
    graph_frames, graph_hashes = [], {}
    for name in ['snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv']:
        path = ROOT / 'data/edge_matrices' / name
        frame = pd.read_csv(path, index_col=0, dtype=str)
        frame.index = frame.index.astype(str)
        frame = frame.astype(np.float32)
        assert list(frame.index) == list(frame.columns)
        raw = frame.to_numpy()
        assert np.isin(raw, [0, 1]).all() and np.array_equal(raw, raw.T)
        graph_frames.append(frame)
        graph_hashes[name] = sha(path)
    records, all_timing = [], []
    if not args.smoke:
        meropenem = ROOT / 'experiments/combined_amr_meropenem_pilot'
        verify(meropenem)
        prior = pd.read_csv(meropenem / 'metrics.csv').to_dict('records')
        assert set(r['model'] for r in prior) == set(MODELS)
        records.extend(prior)
        save(out / 'reused_meropenem.json', dict(folder=str(meropenem.relative_to(ROOT)), complete_sha256=sha(meropenem / 'complete.json')))
    original_manifest = json.loads((STRING / 'manifest.json').read_text())
    for drug in settings['drugs'][:1] if args.smoke else settings['drugs']:
        folder = out / drug
        folder.mkdir(exist_ok=True)
        if (folder / 'complete.json').exists():
            verify(folder)
            records.extend(pd.read_csv(folder / 'metrics.csv').to_dict('records'))
            all_timing.extend(json.loads((folder / 'training_summary.json').read_text()))
            report(out, records)
            continue
        tick = time.monotonic()
        original = STRING / drug
        verify(original)
        labels_path = ROOT / 'data' / ('labels.csv' if drug == 'Ceftriaxone' else f'labels_{drug}.csv')
        assert sha(labels_path) == original_manifest['label_checksums'][drug]
        labels = pd.read_csv(labels_path, dtype={'id': str})
        assert not labels.id.duplicated().any()
        ids = labels.id.tolist()
        lookup = {s: i for i, s in enumerate(ids)}
        split = json.loads((original / 'split.json').read_text())
        positions = [np.array([lookup[s] for s in split[k]]) for k in ['train', 'validation', 'test']]
        assert len(set(sum(split.values(), []))) == len(ids) == sum(map(len, split.values()))
        assert set(sum(split.values(), [])) == set(ids)
        save(folder / 'split.json', split)
        print('PREPARING', drug, len(ids), 'isolates', flush=True)
        extra, vocabulary, annotation_hashes, qc = prepare_annotations(ids, split, folder)
        print(drug, 'AMR/virulence features', len(vocabulary), flush=True)
        genes = all_genes[[gene_lookup[s] for s in ids]]
        feature_dir = ROOT / 'data' / ('node_features' if drug == 'Ceftriaxone' else f'node_features_{drug}')
        paths = [feature_dir / (s + '.pt') for s in ids]
        unitigs = torch.stack([torch.load(p, weights_only=True).float().flatten() for p in paths]).to(device)
        assert torch.isfinite(unitigs).all() and unitigs.std() > 0
        graphs = [normalized_adjacency(frame.loc[ids, ids].to_numpy()).to(device) for frame in graph_frames]
        y = labels[drug].to_numpy(dtype=np.float32)
        assert np.isin(y, [0, 1]).all()
        for p in positions:
            assert len(np.unique(y[p])) == 2
        previous_predictions = pd.read_csv(original / 'test_predictions.csv', dtype={'isolate_id': str})
        assert previous_predictions.isolate_id.tolist() == split['test']
        assert np.array_equal(previous_predictions.derived_label.to_numpy(), y[positions[2]])
        save(folder / 'manifest.json', dict(antibiotic=drug, unitig_features=unitigs.shape[1], extra_features=len(vocabulary),
            split_sizes={k: len(v) for k, v in split.items()}, class_counts={k: dict(susceptible=int((y[p] == 0).sum()), resistant=int((y[p] == 1).sum())) for k, p in zip(['train', 'validation', 'test'], positions)},
            root_manifest_sha256=sha(out / 'manifest.json'), original_complete_sha256=sha(original / 'complete.json'),
            label_sha256=sha(labels_path), graph_hashes=graph_hashes, unitig_checksums={str(p.relative_to(ROOT)): sha(p) for p in paths},
            annotation_checksums=annotation_hashes, vocabulary_sha256=sha(folder / 'vocabulary.tsv')))
        scores, timing, control_initial = [], [], None
        for name in MODELS[:4]:
            measured, probs = train_model(name, drug, folder, unitigs, graphs, genes, adjacency, extra, y, positions, device, args.smoke, out / 'progress.json')
            if name == 'matched_zero_control':
                control_initial = measured['initial_parameter_sha256']
            if name == 'combined_amr_virulence':
                assert control_initial == measured['initial_parameter_sha256']
            timing.append(measured)
            save(folder / 'training_summary.json', timing)
            if not args.smoke:
                score = dict(antibiotic=drug, model=name, **metrics(y[positions[2]], probs))
                scores.append(score)
                pd.DataFrame(dict(isolate_id=split['test'], derived_label=y[positions[2]].astype(int), probability=probs)).to_csv(folder / (name + '_test_predictions.csv'), index=False)
                pd.DataFrame(scores).to_csv(folder / 'metrics.csv', index=False)
                print('SCORED', json.dumps(score), flush=True)
        if args.smoke:
            save(folder / 'SMOKE.json', dict(status='success', all_four_models=True, test_evaluated=False,
                matched_initialization=True, checkpoint_reload_verified=True, supplementary_gradient_verified=True))
            print('SMOKE COMPLETE; test not evaluated', flush=True)
            return
        scores.extend(r for r in json.loads((original / 'metrics.json').read_text()) if r['model'] in ['string_gnn', 'logistic'])
        assert len(scores) == 6
        pd.DataFrame(scores).to_csv(folder / 'metrics.csv', index=False)
        save(folder / 'complete.json', dict(status='complete', seconds=time.monotonic() - tick,
            outputs={p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'complete.json'}))
        records.extend(scores)
        all_timing.extend(timing)
        report(out, records)
        save(out / 'training_summary.json', all_timing)
        print('DRUG COMPLETE', drug, 'seconds', round(time.monotonic() - tick), flush=True)
        del unitigs, graphs, genes, extra
        torch.cuda.empty_cache()
    assert len(records) == 36
    report(out, records, complete=True)
    save(out / 'complete.json', dict(status='complete', antibiotics=6, models_per_antibiotic=6,
        total_seconds=time.monotonic() - started, metrics_sha256=sha(out / 'metrics.csv'),
        report_sha256=sha(out / 'REPORT.md'), children={d: sha(out / d / 'complete.json') for d in settings['drugs']}))
    save(out / 'progress.json', dict(status='complete', antibiotics=6, models_per_antibiotic=6))
    print('ALL COMPARISONS COMPLETE', round(time.monotonic() - started), 'seconds', flush=True)


if __name__ == '__main__':
    main()
