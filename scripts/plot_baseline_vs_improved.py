"""Matplotlib comparison of paired genomic AMR-GNN and its supplemented extension."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/combined_amr_all_antibiotics'
OUT = SOURCE / 'baseline_vs_improved'
DRUGS = ['Ceftriaxone', 'Ciprofloxacin', 'Gentamicin', 'Meropenem', 'Tetracycline', 'Tobramycin']
MODELS = ['genomic_gnn', 'combined_amr_virulence']
METRICS = [('auroc', 'AUROC'), ('balanced_accuracy', 'Balanced accuracy'), ('resistant_f1', 'Resistant-class F1')]


def main():
    receipt = json.loads((SOURCE / 'complete.json').read_text())
    data_hash = hashlib.sha256((SOURCE / 'metrics.csv').read_bytes()).hexdigest()
    assert data_hash == receipt['metrics_sha256'], 'Source metrics differ from completion receipt'
    data = pd.read_csv(SOURCE / 'metrics.csv')
    paired = data[data.model.isin(MODELS)].copy()
    assert len(paired) == 12 and not paired.duplicated(['antibiotic', 'model']).any()
    assert set(paired.antibiotic) == set(DRUGS)
    assert paired.groupby('antibiotic').test_n.nunique().eq(1).all()
    for metric, _ in METRICS:
        assert paired[metric].between(0, 1).all()
    OUT.mkdir(parents=True, exist_ok=True)
    paired.to_csv(OUT / 'plot_data.csv', index=False)
    colors = ['#467FA7', '#287F72']
    ink, muted = '#17334A', '#526677'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titleweight': 'bold',
                         'axes.labelcolor': muted, 'text.color': ink, 'xtick.color': muted, 'ytick.color': ink})
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.8), sharey=True)
    fig.subplots_adjust(left=.115, right=.985, top=.76, bottom=.20, wspace=.14)
    y = np.arange(len(DRUGS))
    means = []
    for ax, (metric, title) in zip(axes, METRICS):
        pivot = paired.pivot(index='antibiotic', columns='model', values=metric).reindex(index=DRUGS, columns=MODELS)
        for j, model in enumerate(MODELS):
            values = pivot[model].to_numpy()
            bars = ax.barh(y + (-.19 if j == 0 else .19), values, height=.33, color=colors[j], zorder=3)
            ax.bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=4, fontsize=9, color=ink)
        ax.set_title(title, fontsize=15, pad=15, color=ink)
        ax.set_xlim(0, 1.13)
        ax.set_xticks(np.arange(0, 1.01, .2))
        ax.set_xlabel('Test score', fontsize=10, labelpad=7)
        ax.set_yticks(y, DRUGS)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#DCE5EB', linewidth=.8)
        ax.tick_params(axis='y', length=0, pad=9)
        ax.tick_params(axis='x', length=0)
        for side in ['top', 'right', 'left']:
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#DCE5EB')
        base, improved = pivot.mean().loc[MODELS]
        ax.text(.5, -.22, f'Mean: {base:.3f} → {improved:.3f}  (+{improved-base:.3f})',
                transform=ax.transAxes, ha='center', va='top', fontsize=11, color=ink)
        means.append(dict(metric=metric, baseline=float(base), improved=float(improved), difference=float(improved-base)))
    axes[0].invert_yaxis()
    fig.suptitle('Baseline AMR-GNN vs improved model', fontsize=23, fontweight='bold', x=.5, y=.975)
    fig.text(.5, .915, 'Improved model adds STRING gene-network and AMR/virulence features to the genomic branch',
             ha='center', fontsize=12, color=muted)
    fig.legend(handles=[Patch(facecolor=colors[0], label='Baseline AMR-GNN: unitigs + SNP/FCGR'),
                        Patch(facecolor=colors[1], label='Improved: + STRING + AMR/virulence')],
               loc='upper center', bbox_to_anchor=(.5, .875), ncol=2, frameon=False, fontsize=11, columnspacing=2.5)
    fig.text(.115, .034, 'One matched 80/10/10 split per antibiotic; historical MIC-derived labels. Means are unweighted across six drugs.',
             fontsize=9, color=muted)
    fig.text(.115, .010, 'Baseline uses paired genomic retraining, not the historical ten-split average. No repeated-split uncertainty is shown.',
             fontsize=9, color=muted)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / ('baseline_vs_improved.' + extension), dpi=240, facecolor='white')
    plt.close(fig)
    pd.DataFrame(means).to_csv(OUT / 'mean_comparison.csv', index=False)
    (OUT / 'provenance.json').write_text(json.dumps(dict(source=str((SOURCE/'metrics.csv').relative_to(ROOT)),
        source_sha256=data_hash, models=MODELS, metrics=[m for m, _ in METRICS],
        protocol='One identical per-drug stratified80/10/10 split; no error bars', means=means), indent=2)+'\n')
    print(pd.DataFrame(means).to_string(index=False))
    print(OUT / 'baseline_vs_improved.png')


if __name__ == '__main__':
    main()
