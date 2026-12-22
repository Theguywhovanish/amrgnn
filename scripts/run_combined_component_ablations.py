"""Matched leave-one-component-out experiments; no logistic models."""
import argparse
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
import train_fully_combined_mutations as base
import train_combined_antibiotic_comparison as training
from train_combined_rs_pilot import Genomic
from train_string_rs_exploratory import ROOT, save, sha

OUT = ROOT / 'experiments/combined_component_ablations_all8'
VARIANTS = ['without_virulence', 'without_STRING', 'without_mutations']
ORIGINAL_SAVE = base.save
ORIGINAL_TRAIN = base.train_model


class WithoutString(nn.Module):
    def __init__(self, unitigs, genes, adjacency, extra):
        super().__init__()
        self.genomic = Genomic(unitigs, 32)
        self.amr = nn.Sequential(nn.Linear(extra, 32, bias=False), nn.ReLU(), nn.Dropout(.3))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))

    def forward(self, unitigs, graphs, gene_features, indices, extra):
        return self.head(torch.cat([self.genomic(unitigs, graphs)[indices], self.amr(extra)], 1)).flatten()


def report():
    records = []
    pairs = []
    keys = ['auroc', 'pr_auc_ap', 'balanced_accuracy', 'resistant_f1', 'resistant_recall', 'specificity', 'mcc']
    for variant in VARIANTS:
        for path in (OUT / variant).glob('split_*/*/metrics.json'):
            row = json.loads(path.read_text())
            row['variant'] = variant
            records.append(row)
            ref = ROOT / f"experiments/fully_combined_mutations_all8/split_{int(row['split']):02d}" / row['antibiotic']
            assert json.loads((ref / 'split.json').read_text()) == json.loads((path.parent / 'split.json').read_text())
            a = pd.read_csv(ref / 'test_predictions.csv', dtype={'isolate_id': str})
            b = pd.read_csv(path.parent / 'test_predictions.csv', dtype={'isolate_id': str})
            assert a.isolate_id.tolist() == b.isolate_id.tolist()
            assert a.laboratory_label.tolist() == b.laboratory_label.tolist()
            previous = json.loads((ref / 'metrics.json').read_text())
            pairs.append(dict(antibiotic=row['antibiotic'], split=row['split'], variant=variant,
                              **{k+'_delta': row[k]-previous[k] for k in keys}))
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).sort_values(['antibiotic', 'variant', 'split'])
    assert not df.duplicated(['antibiotic', 'variant', 'split']).any()
    df.to_csv(OUT / 'metrics.csv', index=False)
    summary = df.groupby(['antibiotic', 'variant'])[keys].agg(['mean', 'std'])
    summary.to_csv(OUT / 'summary.csv')
    pd.DataFrame(pairs).to_csv(OUT / 'paired_comparison.csv', index=False)
    full = pd.read_csv(ROOT / 'experiments/fully_combined_mutations_all8/metrics.csv').groupby('antibiotic').auroc.mean()
    auc = df.groupby(['antibiotic', 'variant']).auroc.mean().unstack()
    auc.insert(0, 'full_combined', full)
    (OUT / 'REPORT.md').write_text('# Combined model component ablation\n\n'
        + f'{len(df)}/240 evaluations available. Eight antibiotics, ten matched random holdouts each. No logistic models.\n\n'
        + 'Without virulence removes explicit VIRULENCE-only accession columns; accessions annotated AMR are retained. STRING inputs remain unchanged, so this is not removal of every possible virulence signal. Without STRING removes the entire STRING GNN and uses a 64-wide genomic/supplement fusion. Without mutations restores the preceding AMR/VF supplement; 60 exactly matched previous fits are verified and reused. Twenty additional fits cover Levofloxacin and Imipenem.\n\n'
        + 'Same unitigs, laboratory labels, splits, training-only feature vocabularies, seed222 and combined optimization protocol. Removing branches/features changes architecture/initialization; results assess each pipeline, not an isolated causal effect.\n\nMean AUROC:\n\n```text\n'
        + auc.round(4).to_string() + '\n```\n\nAll metrics (mean / split SD):\n\n```text\n'
        + summary.round(3).to_string() + '\n```\n\nExploratory repeated holdouts, not ten-fold CV. Transductive isolate graphs; overlapping-split SD is not a confidence interval. Missing mutation calls are not confirmed wild type.\n')
    save(OUT / 'progress.json', dict(status='complete' if len(df)==240 else 'running', completed=len(df), total=240))
    return df


def reuse_without_mutations():
    for number in range(1, 11):
        for drug in base.DRUGS:
            source = ROOT / f'experiments/paper_selected_combined/split_{number:02d}' / drug
            folder = OUT / 'without_mutations' / f'split_{number:02d}' / drug
            folder.mkdir(parents=True, exist_ok=True)
            full = ROOT / f'experiments/fully_combined_mutations_all8/split_{number:02d}' / drug
            assert json.loads((source/'split.json').read_text()) == json.loads((full/'split.json').read_text())
            a = json.loads((source/'feature_manifest.json').read_text())
            b = json.loads((full/'feature_manifest.json').read_text())
            assert a['selected_sha256'] == b['selected_sha256']
            for name in ['split.json', 'test_predictions.csv']:
                (folder/name).write_bytes((source/name).read_bytes())
            row = json.loads((source/'metrics.json').read_text())
            row['model'] = 'without_mutations'
            save(folder/'metrics.json', row)
            save(folder/'reuse.json', dict(source=str(source.relative_to(ROOT)),
                outputs={p: sha(source/p) for p in ['metrics.json', 'test_predictions.csv', 'split.json']},
                rationale='Exact preceding architecture, feature matrix, optimizer, seed and saved split; no retraining required'))
            save(folder/'complete.json', dict(status='complete', reused=True,
                outputs={p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name!='complete.json'}))


def run_variant(variant, smoke):
    def save_with_variant(path, value):
        if path.name == 'manifest.json':
            value.update(variant=variant, ablation_script_sha256=sha(__file__),
                         architecture='genomic32+supplement32 -> head64' if variant=='without_STRING' else 'genomic32+STRING32+supplement32 -> head96')
        ORIGINAL_SAVE(path, value)

    def train(name, drug, folder, unitigs, graphs, genes, adjacency, extra, y, parts, device, smoke, progress):
        number = int(folder.parent.name.split('_')[1])
        _, source = base.paths(number, drug)
        vocab = pd.read_csv(source/'vocabulary.tsv', sep='\t', keep_default_na=False)
        n = len(vocab)
        mask = np.ones(extra.shape[1], dtype=bool)
        if variant == 'without_virulence':
            mask[:n] = vocab.category.map(lambda x: 'AMR' in x.split(';')).to_numpy()
        if variant == 'without_mutations':
            mask[n:] = False
        extra = extra[:, mask]
        manifest = json.loads((folder/'feature_manifest.json').read_text())
        manifest.update(variant=variant, retained_supplement_columns=np.flatnonzero(mask).tolist(),
                        string_branch=variant!='without_STRING')
        if variant == 'without_virulence':
            manifest['amr_vf_accessions'] = vocab.loc[mask[:n], 'canonical_gene_id'].tolist()
        if variant == 'without_mutations':
            manifest['mutation_symbols'] = []
        save(folder/'feature_manifest.json', manifest)
        if variant == 'without_STRING':
            training.Supplemented = WithoutString
        result = ORIGINAL_TRAIN(name, drug, folder, unitigs, graphs, genes, adjacency, extra, y, parts, device, smoke, progress)
        return result

    base.save = save_with_variant
    base.train_model = train
    def variant_report():
        frame = report()
        selected = frame.loc[frame.variant == variant].copy()
        selected.to_csv(base.OUT / 'metrics.csv', index=False)
        return selected

    base.report = variant_report
    base.OUT = OUT / variant
    sys.argv = [sys.argv[0]]
    if smoke:
        # The base smoke output is fixed; redirect its ROOT-derived smoke path below.
        # Use a source namespace copy to choose a variant-specific smoke directory.
        source = (ROOT/'scripts/train_fully_combined_mutations.py').read_text()
        source = source.replace("OUT = ROOT / 'experiments/fully_combined_mutations_smoke'", f"OUT = ROOT / 'experiments/combined_component_ablations_smoke/{variant}'")
        namespace = dict(__name__='ablation_smoke', __file__=str(ROOT/'scripts/train_fully_combined_mutations.py'))
        exec(compile(source, namespace['__file__'], 'exec'), namespace)
        namespace.update(train_model=train, save=save_with_variant)
        sys.argv.append('--smoke')
        namespace['main']()
    else:
        # Apply variant settings before the base resume comparison, not only at save.
        source = (ROOT/'scripts/train_fully_combined_mutations.py').read_text()
        source = source.replace("    if (OUT / 'manifest.json').exists():", "    configure_settings(settings)\n    if (OUT / 'manifest.json').exists():")
        namespace = dict(__name__='ablation_training', __file__=str(ROOT/'scripts/train_fully_combined_mutations.py'))
        exec(compile(source, namespace['__file__'], 'exec'), namespace)
        def configure_settings(value):
            value.update(variant=variant, ablation_script_sha256=sha(__file__),
                         architecture='genomic32+supplement32 -> head64' if variant=='without_STRING' else 'genomic32+STRING32+supplement32 -> head96')
        namespace.update(OUT=base.OUT, train_model=train, save=save_with_variant,
                         report=variant_report, configure_settings=configure_settings)
        namespace['main']()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.variant:
        run_variant(args.variant, args.smoke)
        return
    if args.smoke:
        for variant in VARIANTS:
            subprocess.run([sys.executable, '-u', __file__, '--variant', variant, '--smoke'], check=True, cwd=ROOT)
        return
    reuse_without_mutations()
    report()
    try:
        for variant in VARIANTS:
            save(OUT/'pipeline_status.json', dict(status='running', variant=variant))
            subprocess.run([sys.executable, '-u', __file__, '--variant', variant], check=True, cwd=ROOT)
        df = report()
        assert len(df) == 240
        save(OUT/'complete.json', dict(status='complete', evaluations=240, new_fits=180, reused_fits=60, metrics_sha256=sha(OUT/'metrics.csv')))
        save(OUT/'pipeline_status.json', dict(status='complete'))
    except Exception as error:
        save(OUT/'pipeline_status.json', dict(status='failed', variant=variant, error=str(error)))
        raise


if __name__ == '__main__':
    main()
