"""Paired grouped-fold comparison and descriptive threshold sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/grouped_prediction_analysis_20261119'
OUT.mkdir(parents=True, exist_ok=True)

metric_paths = [ROOT / 'experiments/lineage_grouped_pilot/metrics.csv',
                ROOT / 'experiments/lineage_grouped_remaining_patric/metrics.csv']
folds = pd.concat([pd.read_csv(p) for p in metric_paths], ignore_index=True)
folds['model'] = folds['model'].map({'genomic': 'Baseline GNN', 'full_combined': 'Fully combined',
                                     'without_STRING': 'Without STRING'})
metrics = ['auroc', 'balanced_accuracy', 'resistant_f1', 'resistant_recall']
rows = []
for comparison in [('Without STRING', 'Baseline GNN'), ('Fully combined', 'Baseline GNN')]:
    new, base = comparison
    for metric in metrics:
        pivot = folds.pivot_table(index=['antibiotic', 'fold'], columns='model', values=metric)
        d = (pivot[new] - pivot[base]).dropna()
        stat, p = wilcoxon(d) if len(d) >= 5 and not np.allclose(d, 0) else (np.nan, np.nan)
        rows.append(dict(comparison=f'{new} vs {base}', metric=metric, pairs=len(d),
                         mean_delta=d.mean(), median_delta=d.median(), wins=int((d > 0).sum()),
                         losses=int((d < 0).sum()), wilcoxon_p=p))
paired = pd.DataFrame(rows)
paired.to_csv(OUT / 'paired_grouped_comparisons.csv', index=False)

per_drug = folds.groupby(['antibiotic', 'model'])[metrics].mean().reset_index()
per_drug.to_csv(OUT / 'grouped_mean_metrics.csv', index=False)

model_dirs = {'Baseline GNN': 'genomic', 'Fully combined': 'full_combined', 'Without STRING': 'without_STRING'}
roots = [ROOT / 'experiments/lineage_grouped_pilot/models', ROOT / 'experiments/lineage_grouped_remaining_patric/models']
thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
threshold_rows = []
for root in roots:
    for pred in root.glob('fold_*/**/test_predictions.csv'):
        parts = pred.parts
        fold = next(x for x in parts if x.startswith('fold_'))
        fold_no = int(fold.split('_')[1])
        drug = parts[-3]
        model_dir = parts[-2]
        model = {v: k for k, v in model_dirs.items()}.get(model_dir)
        if model is None:
            continue
        p = pd.read_csv(pred)
        for threshold in thresholds:
            y = p.laboratory_label.to_numpy(dtype=int)
            pred_y = (p.probability.to_numpy() > threshold).astype(int)
            tn = int(((y == 0) & (pred_y == 0)).sum())
            fp = int(((y == 0) & (pred_y == 1)).sum())
            fn = int(((y == 1) & (pred_y == 0)).sum())
            tp = int(((y == 1) & (pred_y == 1)).sum())
            threshold_rows.append(dict(antibiotic=drug, fold=fold_no, model=model, threshold=threshold,
                vme=fn / (fn + tp) if fn + tp else np.nan,
                me=fp / (fp + tn) if fp + tn else np.nan,
                balanced_accuracy=balanced_accuracy_score(y, pred_y),
                resistant_f1=f1_score(y, pred_y, zero_division=0)))
threshold = pd.DataFrame(threshold_rows)
threshold.to_csv(OUT / 'threshold_sensitivity_by_fold.csv', index=False)
threshold_summary = threshold.groupby(['model', 'threshold'])[['vme', 'me', 'balanced_accuracy', 'resistant_f1']].mean().reset_index()
threshold_summary.to_csv(OUT / 'threshold_sensitivity_summary.csv', index=False)

lines = ['# Grouped prediction analysis', '',
         'Ampicillin is excluded. Threshold results are descriptive test-fold sensitivity checks, not tuned validation thresholds.', '',
         '## Paired comparisons', '',
         '| Comparison | Metric | Mean delta | Median delta | Wins | Losses | Wilcoxon p |',
         '|---|---|---:|---:|---:|---:|---:|']
for _, r in paired.iterrows():
    p = 'N/A' if pd.isna(r.wilcoxon_p) else f'{r.wilcoxon_p:.4g}'
    lines.append(f"| {r.comparison} | {r.metric} | {r.mean_delta:+.3f} | {r.median_delta:+.3f} | {int(r.wins)} | {int(r.losses)} | {p} |")
lines += ['', '## Threshold sensitivity', '', 'The threshold summary is in `threshold_sensitivity_summary.csv`. Review VME and ME together; lowering the threshold generally reduces false susceptible errors but increases false resistant errors.', '',
          '## Recommended interpretation', '',
          '- Use the paired grouped results as the primary model comparison.',
          '- Do not claim threshold improvement until thresholds are selected on validation folds and evaluated on untouched test folds.',
          '- The Without STRING branch is the AMR-GNN + AMRFinder comparison used in the current table.']
(OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'wrote {OUT}')
