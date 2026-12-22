"""Matched XGBoost baseline on the same lineage-grouped folds and unitigs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score

from train_string_rs_exploratory import ROOT, metrics

RUNS = [
    (ROOT / 'experiments/lineage_grouped_pilot', ROOT / 'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'),
    (ROOT / 'experiments/lineage_grouped_remaining_patric', ROOT / 'experiments/patric_remaining_labels_2026-11-13'),
]
OUT = ROOT / 'experiments/grouped_xgboost_20261119'
MATRIX = ROOT / 'experiments/paper_unitig_rebuild/merged'
OUT.mkdir(parents=True, exist_ok=True)

def main():
    meta = json.loads((MATRIX / 'matrix.json').read_text())
    lookup = {ident: i for i, ident in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX / 'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    records = []
    for run, labels_dir in RUNS:
        plan = json.loads((run / 'split_plan.json').read_text())
        for fold_idx in range(1, 4):
            for drug, folds in plan.items():
                split = folds[fold_idx - 1]
                ids = sum((split[k] for k in ('train', 'validation', 'test')), [])
                selection = run / 'selection' / f' split_{fold_idx:02d}'.strip() / drug / 'selected_unitigs.tsv'
                rows = pd.read_csv(selection, sep='\t').variant.to_numpy(dtype=np.int64)
                cols = np.array([lookup[s] for s in ids])
                x = ((packed[rows[:, None], cols[None, :] // 8] >> (cols[None, :] % 8)) & 1).T.astype(np.float32)
                label_path = labels_dir / f'labels_{drug}_patric_laboratory.csv'
                if not label_path.exists():
                    label_path = labels_dir / f'labels_{drug}_bvbrc_laboratory.csv'
                y = pd.read_csv(label_path, dtype={'id': str}).set_index('id').loc[ids, drug].to_numpy(dtype=int)
                n_train = len(split['train']); n_val = len(split['validation'])
                train = slice(0, n_train); val = slice(n_train, n_train + n_val); test = slice(n_train + n_val, None)
                ratio = float((y[train] == 0).sum() / max((y[train] == 1).sum(), 1))
                model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=.05,
                    subsample=.8, colsample_bytree=.8, min_child_weight=1, reg_lambda=1.0,
                    objective='binary:logistic', eval_metric='logloss', tree_method='hist',
                    n_jobs=4, random_state=422 + fold_idx, scale_pos_weight=ratio)
                model.fit(x[train], y[train], eval_set=[(x[val], y[val])], verbose=False)
                p = model.predict_proba(x[test])[:, 1]
                truth = y[test]
                score = dict(antibiotic=drug, fold=fold_idx, model='XGBoost', **metrics(truth, p))
                score['vme'] = score['fn'] / (score['fn'] + score['tp']) if score['fn'] + score['tp'] else np.nan
                score['me'] = score['fp'] / (score['fp'] + score['tn']) if score['fp'] + score['tn'] else np.nan
                records.append(score)
                folder = OUT / f'fold_{fold_idx:02d}' / drug
                folder.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({'isolate_id': split['test'], 'laboratory_label': truth, 'probability': p}).to_csv(folder / 'test_predictions.csv', index=False)
                print('DONE', drug, fold_idx, 'AUROC', round(score['auroc'], 3), flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / 'metrics.csv', index=False)
    frame.groupby('antibiotic')[['auroc','balanced_accuracy','resistant_f1','resistant_recall','vme','me']].mean().to_csv(OUT / 'summary.csv')
    (OUT / 'status.json').write_text(json.dumps({'status':'complete','fits':len(frame)}, indent=2))

if __name__ == '__main__':
    main()
