"""Select probability thresholds on grouped validation folds and score test folds."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/grouped_threshold_calibration_20261119'
OUT.mkdir(parents=True, exist_ok=True)
RUNS = [ROOT / 'experiments/lineage_grouped_pilot', ROOT / 'experiments/lineage_grouped_remaining_patric']
MODELS = ['genomic', 'full_combined', 'without_STRING']
THRESHOLDS = np.arange(0.10, 0.91, 0.05)

def scores(y, p, threshold):
    pred = (p > threshold).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return dict(vme=fn / (fn + tp) if fn + tp else np.nan,
                me=fp / (fp + tn) if fp + tn else np.nan,
                balanced_accuracy=balanced_accuracy_score(y, pred),
                resistant_f1=f1_score(y, pred, zero_division=0), tn=tn, fp=fp, fn=fn, tp=tp)

rows = []
for run in RUNS:
    for val_path in run.glob('models/fold_*/**/validation_predictions.csv'):
        folder = val_path.parent
        fold = int(folder.parts[-3].split('_')[1]); drug = folder.parts[-2]; model = folder.parts[-1]
        test_path = folder / 'test_predictions.csv'
        val = pd.read_csv(val_path); test = pd.read_csv(test_path)
        yv = val.laboratory_label.to_numpy(dtype=int); pv = val.probability.to_numpy()
        yt = test.laboratory_label.to_numpy(dtype=int); pt = test.probability.to_numpy()
        candidates = []
        for threshold in THRESHOLDS:
            s = scores(yv, pv, threshold)
            candidates.append((s['balanced_accuracy'], -(s['vme'] + s['me']), -threshold, threshold, s))
        _, _, _, chosen, val_score = max(candidates)
        calibrated = scores(yt, pt, chosen)
        fixed = scores(yt, pt, 0.5)
        rows.append(dict(antibiotic=drug, fold=fold, model=model, threshold=chosen,
                         validation_balanced_accuracy=val_score['balanced_accuracy'],
                         calibrated_vme=calibrated['vme'], calibrated_me=calibrated['me'],
                         calibrated_balanced_accuracy=calibrated['balanced_accuracy'], calibrated_resistant_f1=calibrated['resistant_f1'],
                         fixed_vme=fixed['vme'], fixed_me=fixed['me'], fixed_balanced_accuracy=fixed['balanced_accuracy'], fixed_resistant_f1=fixed['resistant_f1']))
result = pd.DataFrame(rows)
result.to_csv(OUT / 'fold_calibrated_thresholds.csv', index=False)
summary = result.groupby('model')[['threshold','calibrated_vme','calibrated_me','calibrated_balanced_accuracy','calibrated_resistant_f1','fixed_vme','fixed_me','fixed_balanced_accuracy','fixed_resistant_f1']].mean().reset_index()
summary.to_csv(OUT / 'calibrated_vs_fixed_summary.csv', index=False)
by_drug = result.groupby(['antibiotic','model'])[['threshold','calibrated_vme','calibrated_me','calibrated_balanced_accuracy','calibrated_resistant_f1','fixed_vme','fixed_me','fixed_balanced_accuracy','fixed_resistant_f1']].mean().reset_index()
by_drug.to_csv(OUT / 'calibrated_vs_fixed_by_antibiotic.csv', index=False)
print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
