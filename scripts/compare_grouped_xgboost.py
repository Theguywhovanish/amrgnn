from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'experiments/grouped_xgboost_20261119'
xgb = pd.read_csv(out / 'metrics.csv')
gnn = pd.concat([
    pd.read_csv(ROOT / 'experiments/lineage_grouped_pilot/metrics.csv'),
    pd.read_csv(ROOT / 'experiments/lineage_grouped_remaining_patric/metrics.csv'),
], ignore_index=True)
gnn['model'] = gnn['model'].map({'genomic': 'Baseline GNN', 'full_combined': 'Fully combined', 'without_STRING': 'AMR-GNN + AMRFinder'})
gnn['vme'] = gnn['fn'] / (gnn['fn'] + gnn['tp'])
gnn['me'] = gnn['fp'] / (gnn['fp'] + gnn['tn'])
cols = ['antibiotic','model','auroc','balanced_accuracy','resistant_f1','resistant_recall','vme','me']
all_results = pd.concat([gnn[cols], xgb.assign(model='XGBoost')[cols]], ignore_index=True)
overall = all_results.groupby('model')[cols[2:]].mean().reset_index()
by_drug = all_results.groupby(['antibiotic','model'])[cols[2:]].mean().reset_index()
overall.to_csv(out / 'model_comparison_summary.csv', index=False)
by_drug.to_csv(out / 'model_comparison_by_antibiotic.csv', index=False)
lines = ['# Grouped XGBoost comparison', '', 'XGBoost used the same lineage-grouped folds, labels, and train-only selected unitigs as the AMR-GNN evaluation.', '', '## Overall grouped means', '', '| Model | AUROC | Balanced accuracy | Resistant F1 | Resistant recall | VME | ME |', '|---|---:|---:|---:|---:|---:|---:|']
for _, r in overall.iterrows():
    lines.append(f"| {r.model} | {r.auroc:.3f} | {r.balanced_accuracy:.3f} | {r.resistant_f1:.3f} | {r.resistant_recall:.3f} | {r.vme:.3f} | {r.me:.3f} |")
lines += ['', 'XGBoost is an exploratory matched baseline. Its hyperparameters were fixed across antibiotics and were not tuned against the test folds.']
(out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(overall.round(3).to_string(index=False))
