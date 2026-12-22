"""Extend matched AMR/mutation logistic ablation to Levofloxacin and Imipenem."""
import json
import pandas as pd
from sklearn.model_selection import train_test_split
import feature_engineering_mutations as experiment
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import ROOT, save, sha


def main():
    experiment.DRUGS = ['Levofloxacin', 'Imipenem']
    experiment.OUT = ROOT / 'experiments/feature_engineering_mutations_two_more'
    experiment.SOURCE = experiment.OUT / 'inputs'
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for drug in experiment.DRUGS:
        path = ROOT / f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv'
        labels = pd.read_csv(path, dtype={'id': str})
        assert not labels.id.duplicated().any()
        assert set(labels[drug].unique()) == {0, 1}
        provenance[drug] = dict(label_sha256=sha(path), counts=labels[drug].value_counts().to_dict())
        for number in range(1, 11):
            folder = experiment.SOURCE / f'split_{number:02d}' / drug
            folder.mkdir(parents=True, exist_ok=True)
            seed = 521 + number
            train, hold = train_test_split(labels, test_size=.2, stratify=labels[drug], random_state=seed)
            val, test = train_test_split(hold, test_size=.5, stratify=hold[drug], random_state=seed+1)
            split = {k: v.id.tolist() for k, v in [('train', train), ('validation', val), ('test', test)]}
            assert len(set(sum(split.values(), []))) == len(labels)
            save(folder / 'split.json', split)
            _, _, hashes, _ = prepare_annotations(labels.id.tolist(), split, folder)
            save(folder / 'annotation_checksums.json', hashes)
            print('PREPARED', number, drug, flush=True)
    save(experiment.OUT / 'extension_provenance.json', dict(labels=provenance,
        runner_sha256=sha(__file__), protocol='Seeds 522-531; ten repeated stratified holdouts, not ten-fold CV',
        scope='AMR/mutation logistic feature ablation; no unitig or STRING GNN trained'))
    experiment.main(verify_baseline=False)
    manifest = json.loads((experiment.OUT / 'manifest.json').read_text())
    manifest['protocol'] = '20 saved stratified 80/10/10 random splits; three feature sets; L2 logistic C grid .001,.01,.1,1,10; validation weighted logloss; threshold>.5'
    save(experiment.OUT / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
