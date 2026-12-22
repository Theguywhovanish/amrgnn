"""Matched laboratory S/R cross-validation for the baseline and two fusion models."""
import json
import os
import time
import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

import select_paper_unitigs as selector
import train_combined_antibiotic_comparison as trainer
from run_combined_component_ablations import WithoutString
from run_lineage_grouped_pilot import PartitionedModel
from train_combined_amr_pilot import Supplemented, prepare_annotations
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_fully_combined_mutations import ALL_DRUGS, ANNOT, MATRIX
from train_string_rs_exploratory import CONTEXT, ROOT, load_inputs, metrics, save, sha

OUT = ROOT / 'experiments/laboratory_10fold_three_models'
LABELS = ROOT / 'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'
PARTS = ('train', 'validation', 'test')
MODELS = ('Baseline GNN', 'Fully combined', 'Without STRING')
SLUGS = ('baseline_gnn', 'fully_combined', 'without_STRING')
GRAPH_PATHS = [ROOT / 'data/edge_matrices' / name
               for name in ('snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv')]
METRICS = {
    'vme': 'VME (%)', 'me': 'ME (%)', 'auroc': 'AUROC', 'pr_auc_ap': 'PR AUC (AP)',
    'balanced_accuracy': 'Balanced accuracy', 'resistant_f1': 'Resistant F1',
    'resistant_recall': 'Resistant recall', 'specificity': 'Specificity', 'accuracy': 'Accuracy',
    'resistant_precision': 'Resistant precision', 'macro_f1': 'Macro F1', 'mcc': 'MCC',
}


def write_csv(frame, path, *, excel=False):
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False, encoding='utf-8-sig' if excel else 'utf-8')
    temporary.replace(path)


def prepare_folds(labels, n_splits=10):
    plan, assignments = {}, []
    for drug, y in labels.items():
        assert y.index.is_unique and set(y) == {0, 1}
        folds = []
        for fold, (development, test) in enumerate(
            StratifiedKFold(n_splits, shuffle=True, random_state=422).split(y, y), 1
        ):
            try:
                train, val = train_test_split(
                    development, test_size=1/9, stratify=y.iloc[development], random_state=422+fold,
                )
            except ValueError:
                # With four susceptible Ampicillin isolates, a 1/9 validation
                # split can be too small for stratification. Keep one susceptible
                # and one resistant isolate in validation, leaving both classes in
                # the training partition.
                dev_labels = y.iloc[development].to_numpy()
                positive = development[np.flatnonzero(dev_labels == 1)[0]]
                negative = development[np.flatnonzero(dev_labels == 0)[0]]
                val = np.array([positive, negative], dtype=int)
                train = np.array([i for i in development if i not in set(val)], dtype=int)
            if set(y.iloc[val]) != {0, 1} or set(y.iloc[train]) != {0, 1}:
                dev_labels = y.iloc[development].to_numpy()
                positive = development[np.flatnonzero(dev_labels == 1)[0]]
                negative = development[np.flatnonzero(dev_labels == 0)[0]]
                val = np.array([positive, negative], dtype=int)
                train = np.array([i for i in development if i not in set(val)], dtype=int)
            indices = (train, val, test)
            assert np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(y)))
            assert all(set(y.iloc[p]) == {0, 1} for p in indices)
            split = {key: y.index[p].tolist() for key, p in zip(PARTS, indices)}
            folds.append(split)
            assignments.extend((drug, ident, fold) for ident in split['test'])
        assert sorted(ident for split in folds for ident in split['test']) == sorted(y.index)
        plan[drug] = folds
    return plan, pd.DataFrame(assignments, columns=['antibiotic', 'isolate_id', 'test_fold'])


def fit_baseline(folder, x, graph_sets, y, parts, device, fold):
    """Retain the original baseline's full-batch 200-epoch optimization schedule."""
    start = time.monotonic()
    torch.manual_seed(521 + fold)
    model = Genomic(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [50, 100], gamma=.1)
    train, val, test = parts
    ratio = float((y[train] == 0).sum() / (y[train] == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    labels = torch.from_numpy(y).to(device)
    checkpoint = folder / 'best.pt'
    best, best_epoch, history = float('inf'), 0, []
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x[train], graph_sets[0]).flatten(), labels[train])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x[val], graph_sets[1]).flatten(), labels[val]).item()
        history.append(dict(epoch=epoch, train_loss=loss.item(), validation_loss=val_loss))
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), checkpoint)
    save(folder / 'history.json', history)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    with torch.no_grad():
        p = model(x[test], graph_sets[2]).flatten().sigmoid().cpu().numpy()
    return dict(epochs=200, best_epoch=best_epoch, validation_loss=best,
                seconds=time.monotonic()-start), p


def report(records, expected, *, finalize=False):
    frame = pd.DataFrame(records).sort_values(['antibiotic', 'model', 'fold'])
    assert not frame.duplicated(['antibiotic', 'model', 'fold']).any()
    write_csv(frame, OUT / 'fold_metrics.csv')
    if not finalize:
        return
    assert len(frame) == expected
    summary = []
    for (drug, name), block in frame.groupby(['antibiotic', 'model'], sort=False):
        assert sorted(block.fold) == list(range(1, int(block.fold.max()) + 1))
        row = {'Protocol': '10-fold CV', 'Antibiotic': drug, 'Model': name, 'Folds': len(block)}
        for key, title in METRICS.items():
            scale, places = (100, 2) if key in ('vme', 'me') else (1, 3)
            row[title] = f'{block[key].mean()*scale:.{places}f} \u00b1 {block[key].std(ddof=1)*scale:.{places}f}'
        summary.append(row)
    assert len(summary) == frame['antibiotic'].nunique() * len(MODELS)
    write_csv(pd.DataFrame(summary), OUT / 'three_model_10fold_results.csv', excel=True)


def main(antibiotics=None, output_dir=None, label_dir=None, n_folds=10, device_name='cuda'):
    global OUT
    selected_drugs = list(antibiotics or ALL_DRUGS)
    OUT = (Path(output_dir).resolve() if output_dir else ROOT / 'experiments/laboratory_10fold_three_models').resolve()
    labels_dir = (Path(label_dir).resolve() if label_dir else LABELS).resolve()
    started = time.monotonic()
    OUT.mkdir(exist_ok=True)
    (OUT / 'process_id.txt').write_text(str(os.getpid()), encoding='utf-8')
    torch.set_num_threads(4)
    device = torch.device(device_name)
    if device.type == 'cuda':
        assert torch.cuda.is_available(), 'CUDA requested but unavailable'
    label_paths = {}
    for drug in selected_drugs:
        patric = labels_dir / f'labels_{drug}_patric_laboratory.csv'
        bvbrc = labels_dir / f'labels_{drug}_bvbrc_laboratory.csv'
        label_paths[drug] = patric if patric.exists() else bvbrc
        if not label_paths[drug].exists():
            raise FileNotFoundError(f'No label file found for {drug} in {labels_dir}')
    labels = {drug: pd.read_csv(path, dtype={'id': str}).set_index('id')[drug]
              for drug, path in label_paths.items()}
    if n_folds < 2:
        raise ValueError('n_folds must be at least 2')
    plan, assignments = prepare_folds(labels, n_folds)
    expected = len(plan) * n_folds * len(MODELS)
    manifest = dict(
        protocol=f'Stratified {n_folds}-fold CV, each labeled isolate tested exactly once per drug',
        outer_seed=422, validation_seed='422 + fold', validation_fraction='1/9 of development isolates',
        labels='BV-BRC laboratory S/R; intermediate and missing excluded',
        models=list(MODELS), planned_fits=expected,
        unitigs='Pyseer alpha=1, train-only prevalence, duplicate train patterns and selection',
        annotation='AMR/virulence and mutation vocabularies from train isolates only',
        graphs='SNP and FCGR are induced separately per partition, preventing train-to-test message passing; fixed external STRING network',
        cutoff='Strictly above 0.5 is resistant',
        summary='Arithmetic mean and sample SD over folds; VME = FN/(FN+TP), ME = FP/(FP+TN)',
        sources={p.name: sha(p) for p in (
            *label_paths.values(), *GRAPH_PATHS, MATRIX/'matrix.json', MATRIX/'presence.bits',
            ANNOT/'mutation_calls.tsv', CONTEXT/'complete.json', *(
                ROOT/'scripts'/name for name in (
                    'run_three_model_10fold.py', 'select_paper_unitigs.py', 'pyseer_compact_entry.py',
                    'run_lineage_grouped_pilot.py', 'run_combined_component_ablations.py',
                    'train_combined_antibiotic_comparison.py', 'train_combined_amr_pilot.py',
                    'train_combined_rs_pilot.py', 'train_string_rs_exploratory.py')))},
    )
    if (OUT/'manifest.json').exists():
        assert json.loads((OUT/'manifest.json').read_text()) == manifest, 'Run inputs changed'
    save(OUT/'manifest.json', manifest)
    save(OUT/'split_plan.json', plan)
    write_csv(assignments, OUT/'fold_assignments.csv')
    records = []
    current = {}

    def progress(stage, status='running', **extra):
        save(OUT/'pipeline_status.json', dict(status=status, stage=stage, pid=os.getpid(),
             completed=len(records), planned_models=expected, planned_selections=len(plan)*n_folds,
             seconds=time.monotonic()-started, **current, **extra))

    progress('load_inputs')
    all_ids, gene_features, gene_adj = load_inputs(device)
    gene_lookup = {ident: i for i, ident in enumerate(all_ids)}
    meta = json.loads((MATRIX/'matrix.json').read_text())
    lookup = {ident: i for i, ident in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX/'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    frames = []
    for path in GRAPH_PATHS:
        frame = pd.read_csv(path, dtype=str)
        frame = frame.set_index(frame.columns[0]).astype(np.float32)
        assert frame.index.tolist() == frame.columns.tolist()
        frames.append(frame)
    calls = pd.read_csv(ANNOT/'mutation_calls.tsv', sep='\t', dtype=str, keep_default_na=False)
    calls = calls.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    selector.OUT = OUT/'selection'
    selector.LABELS_DIR = labels_dir

    def train_selected(fold, drug, selection):
        current.update(fold=fold, antibiotic=drug)
        progress('training')
        split = plan[drug][fold-1]
        receipt = json.loads((selection/'complete.json').read_text())
        assert sha(selection/'coefficients.tsv') == receipt['coefficients_sha256']
        assert json.loads((selection/'split.json').read_text()) == split
        selected = selection/'selected_unitigs.tsv'
        shared = OUT/'models'/f'fold_{fold:02d}'/drug
        shared.mkdir(parents=True, exist_ok=True)
        pending = []
        for name, slug in zip(MODELS, SLUGS):
            folder = shared/slug
            folder.mkdir(exist_ok=True)
            proof = folder/'complete.json'
            if proof.exists():
                assert all(sha(folder/key) == value for key, value in json.loads(proof.read_text()).items())
                records.append(json.loads((folder/'metrics.json').read_text()))
            else:
                pending.append((name, slug, folder))
        if pending:
            ids = sum((split[key] for key in PARTS), [])
            sizes = np.cumsum([0] + [len(split[key]) for key in PARTS])
            boundaries = list(zip(sizes[:-1], sizes[1:]))
            parts = [np.arange(lo, hi) for lo, hi in boundaries]
            rows = pd.read_csv(selected, sep='\t').variant.to_numpy(dtype=np.int64)
            assert len(np.unique(rows)) == len(rows) > 0
            assert set(rows) <= set(np.load(selection/'representative_rows.npy'))
            cols = np.array([lookup[s] for s in ids])
            x = ((packed[rows[:, None], cols[None, :]//8] >> (cols[None, :] % 8)) & 1).T.copy()
            assert np.all(x[parts[0]].std(axis=0) > 0)
            x = torch.as_tensor(x, device=device, dtype=torch.float32)
            graph_sets = [[normalized_adjacency(f.loc[split[k], split[k]].to_numpy()).to(device)
                           for f in frames] for k in PARTS]
            genes = gene_features[[gene_lookup[s] for s in ids]]
            y = labels[drug].loc[ids].to_numpy(dtype=np.float32)
            extra, accessions, _, _ = prepare_annotations(ids, split, shared)
            symbols = sorted(set().union(*(calls.get(s, set()) for s in split['train'])))
            mutations = torch.tensor([[g in calls.get(s, set()) for g in symbols] for s in ids],
                                     dtype=torch.float32)
            extra = torch.cat([extra, mutations], dim=1)
            save(shared/'inputs.json', dict(split=split, selected_sha256=sha(selected),
                                           accessions=accessions, mutations=symbols))
            for name, slug, folder in pending:
                progress('training', model=name)
                print('TRAIN', fold, drug, name, 'unitigs', len(rows), flush=True)
                if name == MODELS[0]:
                    timing, p = fit_baseline(folder, x, graph_sets, y, parts, device, fold)
                    checkpoint = 'best.pt'
                else:
                    architecture = Supplemented if name == MODELS[1] else WithoutString

                    def build(n_unitigs, n_genes, adjacency, n_extra):
                        model = architecture(n_unitigs, n_genes, adjacency, n_extra)
                        return PartitionedModel(model, boundaries, graph_sets, False)

                    previous = trainer.Supplemented
                    trainer.Supplemented = build
                    try:
                        timing, p = trainer.train_model(
                            'combined_amr_virulence', drug, folder, x, None, genes, gene_adj, extra,
                            y, parts, device, False, folder/'progress.json',
                        )
                    finally:
                        trainer.Supplemented = previous
                    checkpoint = 'combined_amr_virulence_best.pt'
                truth = y[parts[2]]
                assert len(p) == len(truth) and np.isfinite(p).all()
                score = dict(antibiotic=drug, fold=fold, model=name, **metrics(truth, p))
                score['vme'] = score['fn'] / (score['fn'] + score['tp'])
                score['me'] = score['fp'] / (score['fp'] + score['tn'])
                write_csv(pd.DataFrame(dict(isolate_id=split['test'], laboratory_label=truth.astype(int),
                                            probability=p)), folder/'test_predictions.csv')
                save(folder/'training_summary.json', timing)
                save(folder/'metrics.json', score)
                save(folder/'complete.json', {key: sha(folder/key) for key in (
                    'metrics.json', 'test_predictions.csv', 'training_summary.json', checkpoint)})
                records.append(score)
                report(records, expected)
                print('DONE', len(records), '/', expected, fold, drug, slug, 'AUROC', score['auroc'], flush=True)
        current.clear()
        progress('unitig_selection')

    try:
        progress('unitig_selection')
        selector.main(plan, on_selected=train_selected, supplied_protocol=manifest['protocol'])
        assert len(records) == expected
        for drug, target in labels.items():
            for slug in SLUGS:
                predictions = pd.concat([
                    pd.read_csv(OUT/'models'/f'fold_{i:02d}'/drug/slug/'test_predictions.csv',
                                dtype={'isolate_id': str})
                    for i in range(1, n_folds + 1)
                ]).set_index('isolate_id')
                assert predictions.index.is_unique and set(predictions.index) == set(target.index)
                assert (predictions.laboratory_label == target.loc[predictions.index]).all()
        report(records, expected, finalize=True)
        progress('report', status='complete')
    except Exception as error:
        progress('pipeline', status='failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run resumable 10-fold AMR-GNN training for selected antibiotics.')
    parser.add_argument('--antibiotics', nargs='+', default=list(ALL_DRUGS),
                        help='Antibiotics to train. Defaults to all available labels.')
    parser.add_argument('--output', default=None,
                        help='Output directory. Use a new directory for a separate remaining-antibiotics run.')
    parser.add_argument('--label-dir', default=None,
                        help='Directory containing labels_<drug>_patric_laboratory.csv or labels_<drug>_bvbrc_laboratory.csv.')
    parser.add_argument('--folds', type=int, default=10,
                        help='Number of stratified folds (use 4 for Ampicillin because only four susceptible isolates are available).')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda',
                        help='Training device. Use cpu if the GPU process is terminated externally.')
    args = parser.parse_args()
    main(args.antibiotics, args.output, args.label_dir, args.folds, args.device)
