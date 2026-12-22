"""Dual genomic GNN + STRING GNN + AMR/VF/mutation supplement, matched splits."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from train_combined_rs_pilot import normalized_adjacency
from train_combined_antibiotic_comparison import train_model
from train_string_rs_exploratory import ROOT, DRUGS, save, sha, metrics, load_inputs

ALL_DRUGS = DRUGS + ['Levofloxacin', 'Imipenem']
OUT = ROOT / 'experiments/fully_combined_mutations_all8'
MATRIX = ROOT / 'experiments/paper_unitig_rebuild/merged'
ANNOT = ROOT / 'experiments/species_mutation_annotation'


def paths(number, drug):
    additional = drug not in DRUGS
    selection = ROOT / ('experiments/paper_elastic_net_selection_two_more' if additional else 'experiments/paper_elastic_net_selection') / f'split_{number:02d}' / drug
    features = ROOT / ('experiments/feature_engineering_mutations_two_more/inputs' if additional else 'experiments/paper_selected_combined') / f'split_{number:02d}' / drug
    return selection, features


def report():
    records = [json.loads(p.read_text()) for p in OUT.glob('split_*/*/metrics.json')]
    if not records:
        return
    df = pd.DataFrame(records).sort_values(['antibiotic', 'split'])
    assert not df.duplicated(['antibiotic', 'split']).any()
    df.to_csv(OUT / 'metrics.csv', index=False)
    keys = ['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_f1', 'resistant_recall', 'specificity', 'mcc']
    summary = df.groupby('antibiotic')[keys].agg(['mean', 'std'])
    summary.to_csv(OUT / 'summary.csv')
    pairs = []
    for _, row in df.iterrows():
        n, drug = int(row['split']), row.antibiotic
        references = [('combined_without_mutations', ROOT / f'experiments/paper_selected_combined/split_{n:02d}' / drug / 'metrics.json')]
        for name, path in references:
            if path.exists():
                prior = json.loads(path.read_text())
                assert json.loads((path.parent / 'split.json').read_text()) == json.loads((OUT / f'split_{n:02d}' / drug / 'split.json').read_text())
                pairs.append(dict(antibiotic=drug, split=n, comparator=name, **{k+'_delta': row[k]-prior[k] for k in keys if k in prior}))
    for base in ['feature_engineering_mutations', 'feature_engineering_mutations_two_more']:
        prior = pd.read_csv(ROOT / 'experiments' / base / 'metrics.csv')
        prior = prior[prior.features == 'amr_plus_mutations']
        for _, row in df.merge(prior, on=['antibiotic', 'split'], suffixes=('', '_logistic')).iterrows():
            source = ROOT / 'experiments' / base / f"split_{int(row['split']):02d}" / row.antibiotic / 'amr_plus_mutations_predictions.csv'
            pred = pd.read_csv(source, dtype={'isolate_id': str})
            current = pd.read_csv(OUT / f"split_{int(row['split']):02d}" / row.antibiotic / 'test_predictions.csv', dtype={'isolate_id': str})
            assert pred.isolate_id.tolist() == current.isolate_id.tolist()
            assert pred.laboratory_label.tolist() == current.laboratory_label.tolist()
            pairs.append(dict(antibiotic=row.antibiotic, split=int(row['split']), comparator='amr_mutation_logistic', **{k+'_delta': row[k]-row[k+'_logistic'] for k in keys}))
    pd.DataFrame(pairs).to_csv(OUT / 'paired_comparison.csv', index=False)
    text = '# Fully combined genomic/STRING/AMR/VF/mutation model\n\n'
    text += f'{len(df)}/80 fits complete. Ten repeated stratified random 80/10/10 holdouts per antibiotic, not ten-fold cross-validation. Laboratory S/R labels; intermediate excluded.\n\n'
    text += 'Dual genomic GCN/LMF embedding32 + STRING embedding32 + AMR/VF/mutation embedding32; existing 96-wide fusion head. Mutations appended to the supplement input. Same combined training schedule: seed222, Adam .001, weight decay .0001, clip5, batch32, max100 epochs, patience15, validation weighted logloss.\n\n'
    text += '```text\n' + summary.round(3).to_string() + '\n```\n\n'
    text += 'Training-only phenotype-based unitig selection and annotation/mutation vocabularies. All reported mutation types are candidate predictors; no-call is not confirmed wild type. STRING associations are not necessarily physical interactions. Transductive isolate graphs and representative training-pattern unitigs are reused. Exploratory repeated test inspection; overlapping-split SD is not a confidence interval. Mutation input changes the supplement width and initialization, so comparison does not isolate biological causality.\n'
    (OUT / 'REPORT.md').write_text(text)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--existing-six', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    global OUT
    if args.smoke:
        OUT = ROOT / 'experiments/fully_combined_mutations_smoke'
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), 'CUDA required'
    device = torch.device('cuda')
    assert json.loads((ANNOT / 'complete.json').read_text())['isolates'] == 1667
    mutations = pd.read_csv(ANNOT / 'mutation_calls.tsv', sep='\t', dtype=str, keep_default_na=False)
    calls = mutations.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    dependencies = ['train_fully_combined_mutations.py', 'train_combined_antibiotic_comparison.py', 'train_combined_amr_pilot.py', 'train_combined_rs_pilot.py', 'train_string_rs_exploratory.py']
    settings = dict(drugs=ALL_DRUGS, smoke=args.smoke, architecture='genomic32+STRING32+AMR_VF_mutations32 -> existing head96',
        mutation_sha256=sha(ANNOT / 'mutation_calls.tsv'), sources={p: sha(ROOT / 'scripts' / p) for p in dependencies},
        training='seed222 Adam .001 wd .0001 clip5 batch32 max100 patience15; validation weighted logloss; threshold>.5',
        labels='BV-BRC laboratory S/R, intermediate/missing excluded', split_seeds=list(range(522, 532)))
    if (OUT / 'manifest.json').exists():
        assert json.loads((OUT / 'manifest.json').read_text()) == settings, 'Run sources changed'
    save(OUT / 'manifest.json', settings)
    all_ids, all_genes, adjacency = load_inputs(device)
    gene_lookup = {s: i for i, s in enumerate(all_ids)}
    meta = json.loads((MATRIX / 'matrix.json').read_text())
    lookup = {s: i for i, s in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX / 'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    frames = []
    graph_hashes = {}
    for name in ['snps_adj_matrix_573.csv', 'fcgr_adj_matrix_573.csv']:
        path = ROOT / 'data/edge_matrices' / name
        frame = pd.read_csv(path, index_col=0, dtype=str)
        frame.index = frame.index.astype(str)
        assert frame.index.tolist() == frame.columns.tolist()
        frames.append(frame.astype(np.float32))
        graph_hashes[name] = sha(path)
    for number in range(1, 2 if args.smoke else 11):
        for drug in (DRUGS[:1] if args.smoke else DRUGS if args.existing_six else ALL_DRUGS):
            folder = OUT / f'split_{number:02d}' / drug
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'complete.json').exists():
                receipt = json.loads((folder / 'complete.json').read_text())
                assert all(sha(folder / p) == h for p, h in receipt['outputs'].items())
                continue
            selection, source = paths(number, drug)
            receipt = json.loads((selection / 'complete.json').read_text())
            assert sha(selection / 'coefficients.tsv') == receipt['coefficients_sha256']
            split = json.loads((selection / 'split.json').read_text())
            assert split == json.loads((source / 'split.json').read_text())
            labelpath = ROOT / f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv'
            labels = pd.read_csv(labelpath, dtype={'id': str})
            ids = labels.id.tolist()
            assert len(set(sum(split.values(), []))) == sum(map(len, split.values())) == len(ids)
            assert set(sum(split.values(), [])) == set(ids)
            index = {s: i for i, s in enumerate(ids)}
            parts = [np.array([index[s] for s in split[k]]) for k in ['train', 'validation', 'test']]
            rows = pd.read_csv(selection / 'selected_unitigs.tsv', sep='\t').variant.to_numpy(dtype=np.int64)
            assert len(set(rows)) == len(rows) > 0
            assert set(rows) <= set(np.load(selection / 'representative_rows.npy'))
            cols = np.array([lookup[s] for s in ids])
            values = ((packed[rows[:, None], cols[None, :]//8] >> (cols[None, :] % 8)) & 1).T.copy().astype(np.float32)
            assert np.all(values[parts[0]].std(axis=0) > 0)
            unitigs = torch.tensor(values, device=device)
            graphs = [normalized_adjacency(f.loc[ids, ids].to_numpy()).to(device) for f in frames]
            genes = all_genes[[gene_lookup[s] for s in ids]]
            frame = pd.read_csv(source / 'amr_virulence_presence.tsv', sep='\t', dtype={'isolate_id': str}).set_index('isolate_id')
            vocabulary = pd.read_csv(source / 'vocabulary.tsv', sep='\t', keep_default_na=False)
            assert frame.columns.tolist() == vocabulary.canonical_gene_id.tolist()
            assert (frame.loc[split['train']].sum(axis=0) > 0).all()
            symbols = sorted(set().union(*(calls.get(s, set()) for s in split['train'])))
            mutation = np.array([[float(g in calls.get(s, set())) for g in symbols] for s in ids], dtype=np.float32)
            extra = torch.from_numpy(np.concatenate([frame.loc[ids].to_numpy(dtype=np.float32), mutation], axis=1))
            assert np.isin(extra.numpy(), [0, 1]).all() and len(symbols) > 0
            y = labels[drug].to_numpy(dtype=np.float32)
            assert all(set(y[p]) == {0, 1} for p in parts)
            save(folder / 'split.json', split)
            save(folder / 'feature_manifest.json', dict(unitig_rows=rows.tolist(), amr_vf_accessions=frame.columns.tolist(), mutation_symbols=symbols,
                mutation_encoding='Reported=1, no reported call=0; not confirmed wild type', graph_sha256=graph_hashes,
                selected_sha256=sha(selection / 'selected_unitigs.tsv'), source_matrix_sha256=sha(source / 'amr_virulence_presence.tsv'),
                source_vocabulary_sha256=sha(source / 'vocabulary.tsv'), label_sha256=sha(labelpath)))
            print('TRAIN', number, drug, 'unitigs', len(rows), 'AMR/VF', frame.shape[1], 'mutations', len(symbols), flush=True)
            measured, p = train_model('combined_amr_virulence', drug, folder, unitigs, graphs, genes, adjacency, extra, y, parts, device, args.smoke, OUT / 'current_training.json')
            save(folder / 'training_summary.json', measured)
            if args.smoke:
                save(folder / 'SMOKE.json', dict(status='success', test_evaluated=False, checkpoint_reload_verified=True, supplement_gradient_verified=True))
                print('SMOKE SUCCESS; test not evaluated', flush=True)
                return
            score = dict(antibiotic=drug, split=number, model='fully_combined_mutations', **metrics(y[parts[2]], p))
            pd.DataFrame(dict(isolate_id=split['test'], laboratory_label=y[parts[2]].astype(int), probability=p)).to_csv(folder / 'test_predictions.csv', index=False)
            save(folder / 'metrics.json', score)
            save(folder / 'complete.json', dict(status='complete', outputs={p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'complete.json'}))
            df = report()
            save(OUT / 'progress.json', dict(status='training', completed=len(df), total=80, antibiotic=drug, split=number))
            print('COMPLETE', len(df), '/80', drug, number, 'AUROC', score['auroc'], flush=True)
            del unitigs, graphs, genes, extra
            torch.cuda.empty_cache()
    df = report()
    if len(df) == 80:
        save(OUT / 'complete.json', dict(status='complete', fits=80, metrics_sha256=sha(OUT / 'metrics.csv')))
        save(OUT / 'progress.json', dict(status='complete', completed=80, total=80))
    else:
        save(OUT / 'progress.json', dict(status='waiting_for_additional_unitigs', completed=len(df), total=80))


if __name__ == '__main__':
    main()
