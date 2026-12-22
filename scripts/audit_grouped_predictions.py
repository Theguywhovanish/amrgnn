"""Audit group effects and validation-selected cutoffs using saved GNN checkpoints."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

from run_lineage_grouped_pilot import (
    ANNOT, LABELS, MATRIX, MODELS, OUT, ROOT, Genomic, PartitionedModel,
    Supplemented, WithoutString, load_inputs, normalized_adjacency, sha, training,
)

DEST = OUT / 'prediction_audit'


def auc(frame):
    if frame.laboratory_label.nunique() == 2:
        return roc_auc_score(frame.laboratory_label, frame.probability)
    return np.nan


def group_audit(frame):
    counts = frame.groupby('group').laboratory_label.agg(['size', 'sum'])
    largest = counts['size'].idxmax()
    details = []
    for group, samples in frame.groupby('group'):
        r = int(samples.laboratory_label.sum())
        s = len(samples) - r
        details.append(dict(group=group, susceptible=s, resistant=r, pairs=s*r, auroc=auc(samples)))
    details = pd.DataFrame(details)
    mixed = details[details.pairs > 0]
    r = int(frame.laboratory_label.sum())
    s = len(frame) - r
    return dict(
        susceptible=s, resistant=r, overall_auroc=auc(frame),
        within_group_auroc=np.average(mixed.auroc, weights=mixed.pairs) if len(mixed) else np.nan,
        within_group_equal_weight_auroc=mixed.auroc.mean(), mixed_groups=len(mixed),
        within_pairs=int(mixed.pairs.sum()), all_pairs=s*r,
        largest_group=int(largest), largest_group_n=int(counts.loc[largest,'size']),
        largest_group_resistant=int(counts.loc[largest,'sum']),
        without_largest_auroc=auc(frame[frame.group != largest]),
    ), details


def pick_threshold(y, p):
    # ROC thresholds use >=. Include the current strict 0.5 rule as a candidate.
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    original = np.nextafter(.5, np.inf)
    scores = np.r_[(1 + tpr - fpr)/2, balanced_accuracy_score(y, p >= original)]
    thresholds = np.r_[thresholds, original]
    tied = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
    best = tied[np.argmin(np.abs(thresholds[tied] - original))]
    return float(thresholds[best]), float(scores[best])


def calls(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(balanced_accuracy=balanced_accuracy_score(y, pred),
                resistant_recall=tp/(tp+fn), specificity=tn/(tn+fp),
                resistant_f1=f1_score(y, pred), tn=tn, fp=fp, fn=fn, tp=tp)


def main():
    DEST.mkdir(exist_ok=True)
    plan = json.loads((OUT/'split_plan.json').read_text())
    groups = pd.read_csv(OUT/'groups.tsv', sep='\t', dtype={'id':str}).set_index('id').group
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_ids, all_genes, adj = load_inputs(device)
    gene_index = {ident:i for i,ident in enumerate(all_ids)}
    meta = json.loads((MATRIX/'matrix.json').read_text())
    unitig_index = {ident:i for i,ident in enumerate(meta['isolates'])}
    packed = np.memmap(MATRIX/'presence.bits', dtype=np.uint8, mode='r', shape=tuple(meta['shape']))
    graphs = []
    for name in ['snps', 'fcgr']:
        frame = pd.read_csv(ROOT/f'data/edge_matrices/{name}_adj_matrix_573.csv', dtype=str)
        graphs.append(frame.set_index(frame.columns[0]).astype(np.float32))
    mutation = pd.read_csv(ANNOT/'mutation_calls.tsv', sep='\t', dtype=str, keep_default_na=False)
    mutations = mutation.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    audits, per_group, scores, val_rows = [], [], [], []
    for drug, folds in plan.items():
        truth = pd.read_csv(LABELS/f'labels_{drug}_bvbrc_laboratory.csv', dtype={'id':str}).set_index('id')[drug]
        for fold, split in enumerate(folds,1):
            shared = OUT/f'models/fold_{fold:02d}'/drug
            source = OUT/f'selection/split_{fold:02d}'/drug/'selected_unitigs.tsv'
            spec = json.loads((shared/'inputs.json').read_text())
            assert spec['split'] == split and spec['selected_sha256'] == sha(source)
            # Replay validation and test as separate graphs, as in the original run.
            val, test = split['validation'], split['test']
            ids = val + test
            val_pos = np.arange(len(val))
            test_pos = np.arange(len(val),len(ids))
            boundaries = [(0,len(val)), (len(val),len(ids))]
            graph_sets = [[normalized_adjacency(f.loc[part,part].to_numpy()).to(device)
                           for f in graphs] for part in (val,test)]
            rows = pd.read_csv(source, sep='\t').variant.to_numpy(dtype=np.int64)
            cols = np.array([unitig_index[s] for s in ids])
            bits = (packed[rows[:,None],cols[None,:]//8] >> (cols[None,:]%8)) & 1
            x = torch.tensor(bits.T.copy(), device=device, dtype=torch.float32)
            genes = all_genes[[gene_index[s] for s in ids]]
            genes_present = pd.read_csv(shared/'amr_virulence_presence.tsv', sep='\t',
                                        dtype={'isolate_id':str}).set_index('isolate_id')
            amr = genes_present.loc[ids,spec['accessions']].to_numpy(dtype=np.float32)
            mut = np.array([[g in mutations.get(s,set()) for g in spec['mutations']] for s in ids], dtype=np.float32)
            extra = torch.from_numpy(np.concatenate([amr,mut],axis=1))
            for name in MODELS:
                keys = dict(antibiotic=drug, fold=fold, model=name)
                folder = shared/name
                saved = pd.read_csv(folder/'test_predictions.csv', dtype={'isolate_id':str})
                assert saved.isolate_id.tolist() == test
                assert saved.laboratory_label.tolist() == truth.loc[test].tolist()
                saved['group'] = saved.isolate_id.map(groups)
                assert saved.group.notna().all()
                audit, details = group_audit(saved)
                audits.append(dict(**keys, **audit))
                per_group.append(details.assign(**keys))

                if name == 'genomic':
                    model = Genomic(len(rows))
                else:
                    cls = WithoutString if name == 'without_STRING' else Supplemented
                    model = cls(len(rows),genes.shape[1],adj,extra.shape[1])
                model = PartitionedModel(model,boundaries,graph_sets,name=='genomic').to(device)
                model.load_state_dict(torch.load(folder/'combined_amr_virulence_best.pt',
                                                 weights_only=True,map_location=device))
                def predict(indices):
                    return training.predict(model,'combined_amr_virulence',x,None,genes,extra,indices,device).astype(float)
                replay = predict(test_pos)
                assert np.allclose(replay,saved.probability,atol=2e-6,rtol=0), keys
                vp = predict(val_pos)
                vy = truth.loc[val].to_numpy()
                threshold, val_ba = pick_threshold(vy,vp)
                val_rows.append(pd.DataFrame(dict(**keys,isolate_id=val,laboratory_label=vy,probability=vp)))
                y = saved.laboratory_label.to_numpy()
                p = saved.probability.to_numpy()
                for rule, pred in [('fixed_0.5',p>.5),('validation_balanced_accuracy',replay>=threshold)]:
                    scores.append(dict(**keys, rule=rule, threshold=.5 if rule=='fixed_0.5' else threshold,
                                       validation_balanced_accuracy=balanced_accuracy_score(vy,vp>.5) if rule=='fixed_0.5' else val_ba,
                                       replay_max_error=float(np.max(np.abs(replay-p))),**calls(y,pred)))
                del model
            print('Verified', drug, fold, flush=True)
    assert len(audits)==72 and len(scores)==144
    df = pd.DataFrame(audits)
    df['delta_without_largest'] = df.without_largest_auroc - df.overall_auroc
    df.to_csv(DEST/'group_audit.csv',index=False)
    pd.concat(per_group,ignore_index=True).to_csv(DEST/'per_group.csv',index=False)
    score = pd.DataFrame(scores)
    score.to_csv(DEST/'threshold_metrics.csv',index=False)
    pd.concat(val_rows,ignore_index=True).to_csv(DEST/'validation_predictions.csv',index=False)
    ranking = df.groupby(['antibiotic','model'])[['overall_auroc','within_group_auroc',
        'within_group_equal_weight_auroc','without_largest_auroc','mixed_groups','delta_without_largest']].mean()
    cutoffs = score.groupby(['antibiotic','model','rule'])[['balanced_accuracy','resistant_recall','specificity','resistant_f1']].mean()
    ranking.to_csv(DEST/'ranking_summary.csv')
    cutoffs.to_csv(DEST/'threshold_summary.csv')
    (DEST/'REPORT.md').write_text(
        '# Grouped prediction audit\n\n'
        'All 72 test prediction sets were replayed from saved checkpoints and matched within 0.000002. '
        'Within-group AUROC weights each mixed group by its susceptible-resistant pair count within each fold. '
        'An equal-group version is also saved. Folds are averaged equally within a drug. '
        'Removing the largest group is a post hoc sensitivity check. An AUROC with only one class is left blank.\n\n'
        'Thresholds maximize validation balanced accuracy, breaking ties by proximity to 0.5. '
        'The selected threshold is applied unchanged to test scores. The original decision rule is strict >0.5. '
        'The validation-selected decision rule uses >=. No checkpoint, features, or split was changed.\n\n'
        '## Ranking\n\n```text\n'+ranking.round(3).to_string()+'\n```\n\n'
        '## Thresholds\n\n```text\n'+cutoffs.round(3).to_string()+'\n```\n',encoding='utf-8')


if __name__=='__main__':
    main()
