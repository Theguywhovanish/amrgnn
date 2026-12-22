"""Compare random CV with lineage-grouped holdout performance."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/generalization_comparison_20261119'
OUT.mkdir(parents=True, exist_ok=True)

random_paths = [
    ROOT / 'experiments/laboratory_10fold_three_models/fold_metrics.csv',
    ROOT / 'experiments/laboratory_10fold_remaining_patric_10/fold_metrics.csv',
]
grouped_paths = [
    ROOT / 'experiments/lineage_grouped_pilot/metrics.csv',
    ROOT / 'experiments/lineage_grouped_remaining_patric/metrics.csv',
]

random = pd.concat([pd.read_csv(p) for p in random_paths], ignore_index=True)
grouped = pd.concat([pd.read_csv(p) for p in grouped_paths], ignore_index=True)
grouped['vme'] = grouped['fn'] / (grouped['fn'] + grouped['tp'])
grouped['me'] = grouped['fp'] / (grouped['fp'] + grouped['tn'])
random['split'] = 'Random 10-fold'
grouped['split'] = 'Lineage holdout'
grouped['model'] = grouped['model'].map({
    'genomic': 'Baseline GNN',
    'full_combined': 'Fully combined',
    'without_STRING': 'Without STRING',
})

metrics = ['auroc', 'balanced_accuracy', 'resistant_f1', 'resistant_recall', 'vme', 'me']
frames = []
for frame in (random, grouped):
    summary = frame.groupby(['antibiotic', 'model'])[metrics].mean().reset_index()
    summary['split'] = frame['split'].iloc[0]
    frames.append(summary)
means = pd.concat(frames, ignore_index=True)
wide = means.pivot(index=['antibiotic', 'model'], columns='split', values=metrics)
wide.columns = [f'{metric}_{"random" if split == "Random 10-fold" else "grouped"}' for metric, split in wide.columns]
wide = wide.reset_index()
for metric in metrics:
    wide[f'{metric}_gap'] = wide[f'{metric}_grouped'] - wide[f'{metric}_random']
wide.to_csv(OUT / 'random_vs_lineage_comparison.csv', index=False)

overall = wide.groupby('model')[[f'{m}_{s}' for m in metrics for s in ('random', 'grouped')]].mean().reset_index()
for metric in metrics:
    overall[f'{metric}_gap'] = overall[f'{metric}_grouped'] - overall[f'{metric}_random']
overall.to_csv(OUT / 'model_overall_generalization.csv', index=False)

lines = [
    '# Random CV versus lineage-grouped generalization',
    '',
    'Ampicillin is excluded. Values are means across antibiotics; gaps are grouped holdout minus random 10-fold.',
    '',
    '## Overall performance',
    '',
    '| Model | AUROC random | AUROC grouped | AUROC gap | Balanced accuracy random | Balanced accuracy grouped | Balanced accuracy gap | F1 random | F1 grouped | F1 gap |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
]
for _, row in overall.iterrows():
    lines.append(f"| {row['model']} | {row['auroc_random']:.3f} | {row['auroc_grouped']:.3f} | {row['auroc_gap']:+.3f} | {row['balanced_accuracy_random']:.3f} | {row['balanced_accuracy_grouped']:.3f} | {row['balanced_accuracy_gap']:+.3f} | {row['resistant_f1_random']:.3f} | {row['resistant_f1_grouped']:.3f} | {row['resistant_f1_gap']:+.3f} |")

lines += ['', '## Largest AUROC generalization drops', '', '| Antibiotic | Model | Random AUROC | Grouped AUROC | Gap |', '|---|---|---:|---:|---:|']
for _, row in wide.nsmallest(10, 'auroc_gap').iterrows():
    lines.append(f"| {row['antibiotic']} | {row['model']} | {row['auroc_random']:.3f} | {row['auroc_grouped']:.3f} | {row['auroc_gap']:+.3f} |")

lines += ['', '## Largest AUROC grouped-holdout results', '', '| Antibiotic | Model | Grouped AUROC | Grouped balanced accuracy |', '|---|---|---:|---:|']
for _, row in wide.nlargest(10, 'auroc_grouped').iterrows():
    lines.append(f"| {row['antibiotic']} | {row['model']} | {row['auroc_grouped']:.3f} | {row['balanced_accuracy_grouped']:.3f} |")

lines += ['', '## Interpretation', '', '- A negative AUROC gap indicates that random CV was optimistic relative to lineage holdout.',
          '- The Without STRING branch is the AMR-GNN + AMRFinder comparison requested for the current table.',
          '- Ampicillin remains excluded because its four-susceptible-isolate result used a separate exploratory fallback.',
          '- The grouped results should be treated as the stronger test of cross-lineage generalization.']
(OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'wrote {OUT}')
