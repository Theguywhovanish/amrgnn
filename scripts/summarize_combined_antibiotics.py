"""Independently verify, compare and plot the completed six-antibiotic sweep."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                            balanced_accuracy_score, f1_score, accuracy_score,
                            precision_score, recall_score, matthews_corrcoef)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/combined_amr_all_antibiotics'
DRUGS = ['Ceftriaxone', 'Ciprofloxacin', 'Gentamicin', 'Meropenem', 'Tetracycline', 'Tobramycin']
MODELS = ['genomic_gnn', 'combined_gnn', 'matched_zero_control', 'combined_amr_virulence', 'string_gnn', 'logistic']
LABELS = ['Genomic', 'Genomic + STRING', 'Zero-input control', '+ AMR/virulence', 'STRING only', 'Gene logistic']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proof(folder):
    data = json.loads((folder / 'complete.json').read_text())
    assert all(digest(folder / k) == v for k, v in data['outputs'].items()), str(folder)


def table(frame):
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
        ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in frame.itertuples(index=False, name=None)])


def main():
    receipt = json.loads((OUT / 'complete.json').read_text())
    assert receipt['status'] == 'complete' and receipt['antibiotics'] == 6
    assert digest(OUT / 'metrics.csv') == receipt['metrics_sha256']
    assert digest(OUT / 'REPORT.md') == receipt['report_sha256']
    for drug, expected in receipt['children'].items():
        assert digest(OUT / drug / 'complete.json') == expected
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for name, expected in manifest['source_hashes'].items():
        assert digest(ROOT / 'scripts' / name) == expected
    df = pd.read_csv(OUT / 'metrics.csv')
    assert len(df) == 36 and not df.duplicated(['antibiotic', 'model']).any()
    annotation_cache, checked_predictions, checked_feature_rows = {}, 0, 0
    feature_rows = []
    for drug in DRUGS:
        folder = ROOT / 'experiments/combined_amr_meropenem_pilot' if drug == 'Meropenem' else OUT / drug
        proof(folder)
        split = json.loads((folder / 'split.json').read_text())
        assert sum(map(len, split.values())) == len(set(sum(split.values(), [])))
        raw_labels = pd.read_csv(ROOT / 'data' / ('labels.csv' if drug == 'Ceftriaxone' else f'labels_{drug}.csv'), dtype={'id': str}).set_index('id')
        original = ROOT / 'experiments/string_rs_exploratory' / drug
        proof(original)
        assert split == json.loads((original / 'split.json').read_text())
        source = json.loads((folder / 'manifest.json').read_text())
        matrix = pd.read_csv(folder / 'amr_virulence_presence.tsv', sep='\t', dtype={'isolate_id': str}).set_index('isolate_id')
        vocabulary = pd.read_csv(folder / 'vocabulary.tsv', sep='\t').canonical_gene_id.tolist()
        assert vocabulary == sorted(vocabulary) == matrix.columns.tolist()
        assert set(matrix.index) == set(raw_labels.index)
        train_union, train_ids = set(), set(split['train'])
        for name, expected in source['annotation_checksums'].items():
            path = ROOT / name
            if name not in annotation_cache:
                actual = digest(path)
                with path.open(encoding='utf-8-sig') as f:
                    rows = list(csv.DictReader(f, delimiter='\t'))
                assert rows and len({r['isolate_id'] for r in rows}) == 1
                detected = {r['canonical_gene_id'] for r in rows if r['call_type'] == 'gene'
                    and r['status'] == 'detected_integrity_unverified' and r['category'] in ['AMR', 'VIRULENCE'] and r['canonical_gene_id']}
                annotation_cache[name] = actual, rows[0]['isolate_id'], detected
            actual, ident, detected = annotation_cache[name]
            assert actual == expected
            assert np.isin(matrix.loc[ident], [0, 1]).all()
            assert set(matrix.columns[matrix.loc[ident].to_numpy() == 1]) == detected.intersection(vocabulary)
            if ident in train_ids:
                train_union.update(detected)
            checked_feature_rows += 1
        assert train_union == set(vocabulary)
        timing = json.loads((folder / 'training_summary.json').read_text())
        init = {r['model']: r['initial_parameter_sha256'] for r in timing if r['model'] in ['matched_zero_control', 'combined_amr_virulence']}
        assert init['matched_zero_control'] == init['combined_amr_virulence']
        for model in MODELS:
            if model in ['logistic', 'string_gnn']:
                pred = pd.read_csv(original / 'test_predictions.csv', dtype={'isolate_id': str})
                probability = pred[model + '_probability'].to_numpy()
            else:
                prediction_folder = ROOT / 'experiments/combined_rs_meropenem_pilot' if drug == 'Meropenem' and model in ['genomic_gnn', 'combined_gnn'] else folder
                pred = pd.read_csv(prediction_folder / (model + '_test_predictions.csv'), dtype={'isolate_id': str})
                probability = pred.probability.to_numpy()
            assert pred.isolate_id.tolist() == split['test']
            y = pred.derived_label.to_numpy()
            assert np.array_equal(y, raw_labels.loc[pred.isolate_id, drug].to_numpy())
            decision = probability > .5
            tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
            actuals = dict(auroc=roc_auc_score(y, probability), pr_auc_ap=average_precision_score(y, probability),
                balanced_accuracy=balanced_accuracy_score(y, decision), accuracy=accuracy_score(y, decision),
                resistant_precision=precision_score(y, decision, zero_division=0), resistant_recall=recall_score(y, decision),
                specificity=tn / (tn + fp), resistant_f1=f1_score(y, decision), macro_f1=f1_score(y, decision, average='macro'),
                mcc=matthews_corrcoef(y, decision), tn=tn, fp=fp, fn=fn, tp=tp, test_n=len(y))
            recorded = df[(df.antibiotic == drug) & (df.model == model)].iloc[0]
            for k, v in actuals.items():
                assert abs(v - recorded[k]) < 1e-10, (drug, model, k)
            checked_predictions += 1
        qc = json.loads((folder / 'feature_qc.json').read_text())
        feature_rows.append(dict(antibiotic=drug, **{k: qc[k] for k in ['features', 'amr_features', 'virulence_features']},
            test_n=len(split['test']), test_susceptible=int((raw_labels.loc[split['test'], drug] == 0).sum()),
            test_resistant=int((raw_labels.loc[split['test'], drug] == 1).sum())))
    comparison = []
    for drug in DRUGS:
        part = df[df.antibiotic == drug].set_index('model')
        result = dict(antibiotic=drug)
        for metric in ['auroc', 'balanced_accuracy', 'resistant_f1', 'resistant_recall', 'specificity']:
            result[metric + '_supplemented'] = float(part.loc['combined_amr_virulence', metric])
            result[metric + '_delta_vs_zero'] = float(part.loc['combined_amr_virulence', metric] - part.loc['matched_zero_control', metric])
            result[metric + '_delta_vs_combined'] = float(part.loc['combined_amr_virulence', metric] - part.loc['combined_gnn', metric])
        result['best_auroc_models'] = ';'.join(part.index[np.isclose(part.auroc, part.auroc.max(), rtol=0, atol=1e-12)])
        result['best_balanced_accuracy_models'] = ';'.join(part.index[np.isclose(part.balanced_accuracy, part.balanced_accuracy.max(), rtol=0, atol=1e-12)])
        comparison.append(result)
    differences = pd.DataFrame(comparison)
    differences.to_csv(OUT / 'supplement_comparison.csv', index=False)
    pd.DataFrame(feature_rows).to_csv(OUT / 'feature_counts.csv', index=False)
    details = ['# Verified six-antibiotic comparison', '',
        'One shared split per drug. STRING/logistic and Meropenem results are reused; four models were newly trained for each of the other five drugs.',
        'All labels are historical Predicted MIC > 2 targets; these results are exploratory.', '']
    for metric, title in [('auroc', 'AUROC'), ('balanced_accuracy', 'Balanced accuracy'), ('resistant_f1', 'Resistant-class F1')]:
        pivot = df.pivot(index='antibiotic', columns='model', values=metric).reindex(index=DRUGS, columns=MODELS)
        pivot.to_csv(OUT / (metric + '_comparison.csv'))
        formatted = pivot.map(lambda x: f'{x:.3f}')
        formatted.columns = LABELS
        formatted.insert(0, 'Antibiotic', formatted.index)
        details += ['## ' + title, '', table(formatted), '']
    improved = {metric: int((differences[metric + '_delta_vs_zero'] > 1e-12).sum()) for metric in ['auroc', 'balanced_accuracy', 'resistant_f1']}
    details += ['## Supplement contribution', '',
        'Compared with the matched zero-input control, supplementary inputs improved: ' + ', '.join(f'{k} for {v}/6 drugs' for k, v in improved.items()) + '.', '',
        'These comparisons do not isolate the need for STRING edges or the genomic branch; an AMR-only baseline was not run.', '',
        '## Feature counts and test class counts', '', table(pd.DataFrame(feature_rows).astype(str)), '',
        '## Verification and limits', '',
        f'Independently reconstructed {checked_feature_rows} supplementary feature rows across six drugs; verified training-only vocabulary unions, identical control/supplement initializations, and all {checked_predictions} model prediction tables and metrics.',
        'One split and one seed per antibiotic. Existing unitig feature selection preceded splitting and may introduce leakage. Transductive isolate graphs include held-out features. Mutation calls, expression, and copy number are omitted. Prior test results had already been viewed; no clinical validation or statistical superiority is established.']
    (OUT / 'COMPARISON.md').write_text('\n'.join(details) + '\n')
    # Scientific figure; fixed scales make comparisons across drugs/models interpretable.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, [('auroc', 'AUROC'), ('balanced_accuracy', 'Balanced accuracy'), ('resistant_f1', 'Resistant-class F1')]):
        values = df.pivot(index='antibiotic', columns='model', values=metric).reindex(index=DRUGS, columns=MODELS).to_numpy()
        image = ax.imshow(values, vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
        ax.set_xticks(range(6), LABELS, rotation=45, ha='right', fontsize=9)
        ax.set_yticks(range(6), DRUGS, fontsize=10)
        ax.set_title(title)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f'{values[i, j]:.3f}', ha='center', va='center', color='white' if values[i, j] >= .7 else 'black', fontsize=9)
    fig.colorbar(image, ax=axes.tolist(), shrink=.75, label='Test score')
    fig.suptitle('Genomic, STRING and AMR/virulence comparison\nOne split per antibiotic; historical MIC-derived labels', fontsize=15)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / ('model_comparison.' + extension), dpi=200)
    plt.close(fig)
    verification = dict(status='verified', model_prediction_tables=checked_predictions, reconstructed_feature_rows=checked_feature_rows,
        source_annotation_files=len(annotation_cache), receipt_sha256=digest(OUT / 'complete.json'),
        outputs={name: digest(OUT / name) for name in ['COMPARISON.md', 'supplement_comparison.csv', 'feature_counts.csv', 'model_comparison.png']})
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification), flush=True)
    print(differences.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
