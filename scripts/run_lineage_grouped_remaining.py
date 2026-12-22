"""Run lineage-grouped CV for the remaining PATRIC-labelled antibiotics."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import audit_lineage_grouped_splits as audit
import run_lineage_grouped_pilot as pilot
import select_paper_unitigs as selector

ROOT = audit.ROOT
SOURCE = ROOT / 'experiments/lineage_grouped_pilot'
OUT = ROOT / 'experiments/lineage_grouped_remaining_patric'
LABELS = ROOT / 'experiments/patric_remaining_labels_2026-11-13'


def build_plan():
    groups = pd.read_csv(SOURCE / 'groups.tsv', sep='\t', dtype=str).set_index('id')
    eligible = groups[groups.ST != '']
    plans, audit_rows = {}, []
    for path in sorted(LABELS.glob('labels_*_patric_laboratory.csv')):
        drug = path.name.removeprefix('labels_').removesuffix('_patric_laboratory.csv')
        if drug == 'Ampicillin':
            continue
        frame = pd.read_csv(path, dtype={'id': str}).set_index('id')
        joined = frame.join(eligible[['group']], how='inner')
        y = joined[drug].to_numpy(dtype=int)
        g = joined.group.to_numpy()
        plans[drug] = []
        for fold, (development, test) in enumerate(audit.choose_folds(y, g, 3, 522), 1):
            dev_y, dev_g = y[development], g[development]
            totals = np.bincount(dev_y, minlength=2)
            candidates = GroupShuffleSplit(n_splits=512, test_size=.20, random_state=1000 + fold)

            def score(pair):
                counts = np.bincount(dev_y[pair[1]], minlength=2)
                return (int((counts < 10).sum() + ((totals - counts) < 10).sum()),
                        np.square(counts / totals - .2).sum())

            tr, va = min(candidates.split(dev_y, groups=dev_g), key=score)
            parts = {'train': development[tr], 'validation': development[va], 'test': test}
            sets = [set(g[p]) for p in parts.values()]
            assert sum(map(len, sets)) == len(set.union(*sets))
            split = {key: joined.index[p].tolist() for key, p in parts.items()}
            plans[drug].append(split)
            for part, p in parts.items():
                s, r = np.bincount(y[p], minlength=2)
                audit_rows.append(dict(antibiotic=drug, fold=fold, partition=part,
                                       susceptible=int(s), resistant=int(r), groups=len(set(g[p])),
                                       excluded_untyped=len(frame) - len(joined)))
    return plans, pd.DataFrame(audit_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('groups.tsv', 'sequence_types.tsv', 'typing_reference.json'):
        shutil.copy2(SOURCE / name, OUT / name)
    plans, fold_audit = build_plan()
    (OUT / 'split_plan.json').write_text(json.dumps(plans, indent=2))
    fold_audit.to_csv(OUT / 'fold_audit.csv', index=False)
    selector.OUT = OUT / 'selection'
    selector.LABELS_DIR = LABELS
    pilot.OUT = OUT
    pilot.LABELS = LABELS
    selector.main(plans)
    pilot.train(plans, False)
    (OUT / 'pipeline_status.json').write_text(json.dumps(dict(
        status='complete', selections=sum(map(len, plans.values())),
        models=sum(map(len, plans.values())) * len(pilot.MODELS),
        antibiotics=sorted(plans)), indent=2))


if __name__ == '__main__':
    main()
