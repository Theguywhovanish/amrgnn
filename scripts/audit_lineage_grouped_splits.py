"""Call exact seven-locus profiles and audit grouped folds before training."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/lineage_grouped_pilot'
LABELS = ROOT / 'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'
LOCI = ['gapA', 'infB', 'mdh', 'pgi', 'phoE', 'rpoB', 'tonB']
COMPLEMENT = str.maketrans('ACGT', 'TGCA')


def fasta(path):
    for record in path.read_text(encoding='ascii').split('>')[1:]:
        header, _, sequence = record.partition('\n')
        yield header.split()[0], ''.join(sequence.split()).upper()


def type_assemblies(ids):
    sys.path.insert(0, str(OUT / 'vendor'))
    import ahocorasick

    reference = OUT / 'reference'
    ref_paths = [reference / f'{locus}.tfa' for locus in LOCI] + [reference / 'klebsiella.txt']
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ref_paths}
    cache = OUT / 'sequence_types.tsv'
    receipt = OUT / 'typing_reference.json'
    if cache.exists() and receipt.exists() and json.loads(receipt.read_text())['sha256'] == hashes:
        cached = pd.read_csv(cache, sep='\t', dtype=str, keep_default_na=False).set_index('id')
        if cached.index.tolist() == ids:
            return cached
    patterns = {}
    for locus in LOCI:
        for header, sequence in fasta(reference / f'{locus}.tfa'):
            allele = header.rsplit('_', 1)[1]
            for strand in (sequence, sequence.translate(COMPLEMENT)[::-1]):
                patterns.setdefault(strand, set()).add((locus, allele))
    matcher = ahocorasick.Automaton()
    for sequence, hits in patterns.items():
        matcher.add_word(sequence, hits)
    matcher.make_automaton()
    profile = pd.read_csv(ref_paths[-1], sep='\t', dtype=str)
    types = {tuple(row[locus] for locus in LOCI): row['ST'] for _, row in profile.iterrows()}
    rows = []
    assemblies = ROOT / 'experiments/paper_unitig_rebuild/genomes'
    for number, isolate in enumerate(ids, 1):
        hits = {locus: set() for locus in LOCI}
        for _, sequence in fasta(assemblies / f'{isolate}.fna'):
            for _, alleles in matcher.iter(sequence):
                for locus, allele in alleles:
                    hits[locus].add(allele)
        profile = tuple(next(iter(hits[locus])) if len(hits[locus]) == 1 else '' for locus in LOCI)
        st = types.get(profile, '') if all(profile) else ''
        rows.append(dict(id=isolate, ST=st, **{locus: ';'.join(sorted(hits[locus])) for locus in LOCI}))
        if number % 100 == 0:
            print('Typed', number, '/', len(ids), flush=True)
    calls = pd.DataFrame(rows).set_index('id')
    calls.to_csv(OUT / 'sequence_types.tsv', sep='\t')
    (OUT / 'typing_reference.json').write_text(json.dumps(dict(
        source='https://github.com/tseemann/mlst/tree/master/db/pubmlst/klebsiella',
        sha256=hashes, method='Exact whole-allele matches on either strand; single unambiguous hit per locus and known seven-allele profile required'), indent=2))
    return calls


def choose_folds(labels, groups, n_folds, seed):
    """Choose class-balanced partitions using counts alone, before fitting models."""
    expected = np.bincount(labels, minlength=2) / n_folds
    best = None
    for candidate in range(seed, seed + 48):
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=candidate)
        splits = list(cv.split(np.zeros(len(labels)), labels, groups))
        counts = np.array([np.bincount(labels[test], minlength=2) for _, test in splits])
        score = (int((counts == 0).sum()), float(np.square((counts - expected) / expected).sum()))
        if best is None or score < best[0]:
            best = score, splits
    return best[1]


def main():
    snp = pd.read_csv(ROOT / 'data/edge_matrices/snps_adj_matrix_573.csv', dtype=str)
    ids = snp.iloc[:, 0].tolist()
    assert ids == snp.columns[1:].tolist() and len(set(ids)) == 1667
    adjacency = snp.iloc[:, 1:].to_numpy(dtype=np.uint8)
    assert np.array_equal(adjacency, adjacency.T) and np.isin(adjacency, [0, 1]).all()
    calls = type_assemblies(ids)
    st = calls.ST.to_numpy()
    same_type = (st[:, None] == st[None, :]) & (st[:, None] != '')
    _, group = connected_components(adjacency | same_type, directed=False)
    # Untyped genomes may bridge typed groups through SNP edges. Exclude them
    # from evaluation while retaining the bridge when defining components.
    assignment = calls.assign(group=group)
    assignment.to_csv(OUT / 'groups.tsv', sep='\t')
    eligible = assignment[assignment.ST != '']
    print('Exact ST calls:', len(eligible), 'STs:', eligible.ST.nunique(),
          'groups:', eligible.group.nunique(), 'largest:', eligible.groupby('group').size().max(), flush=True)
    audit = []
    group_counts = []
    plans = {}
    for path in sorted(LABELS.glob('labels_*_bvbrc_laboratory.csv')):
        drug = path.name.removeprefix('labels_').removesuffix('_bvbrc_laboratory.csv')
        frame = pd.read_csv(path, dtype={'id': str}).set_index('id')
        assert frame.index.is_unique and set(frame.index) <= set(ids) and set(frame[drug]) == {0, 1}
        joined = frame.join(eligible[['group']], how='inner')
        y = joined[drug].to_numpy()
        groups = joined.group.to_numpy()
        for component, values in joined.groupby('group'):
            group_counts.append(dict(antibiotic=drug, group=int(component),
                                     susceptible=int((values[drug]==0).sum()), resistant=int((values[drug]==1).sum())))
        plans[drug] = []
        for fold, (development, test) in enumerate(choose_folds(y, groups, 3, 522), 1):
            dev_labels = y[development]
            dev_groups = groups[development]
            totals = np.bincount(dev_labels, minlength=2)
            candidates = GroupShuffleSplit(n_splits=512, test_size=.20, random_state=1000 + fold)

            def validation_score(pair):
                counts = np.bincount(dev_labels[pair[1]], minlength=2)
                return (int((counts < 10).sum() + ((totals - counts) < 10).sum()),
                        np.square(counts / totals - .2).sum())

            tr, va = min(candidates.split(dev_labels, groups=dev_groups), key=validation_score)
            parts = {'train': development[tr], 'validation': development[va], 'test': test}
            sets = [set(groups[p]) for p in parts.values()]
            assert sum(map(len, sets)) == len(set.union(*sets))
            plans[drug].append({key: joined.index[p].tolist() for key, p in parts.items()})
            for key, p in parts.items():
                s, r = np.bincount(y[p], minlength=2)
                audit.append(dict(antibiotic=drug, fold=fold, partition=key, susceptible=s, resistant=r,
                                  groups=len(set(groups[p])), excluded_untyped=len(frame)-len(joined)))
    pd.DataFrame(audit).to_csv(OUT / 'fold_audit.csv', index=False)
    pd.DataFrame(group_counts).to_csv(OUT / 'group_class_counts.csv', index=False)
    (OUT / 'split_plan.json').write_text(json.dumps(plans, indent=2))


if __name__ == '__main__':
    main()
