"""Tetracycline error audit and ten repeated holdouts, including AMR-only logistic."""
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import sha, save, metrics, balanced_logloss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/tetracycline_laboratory_investigation'
PRIOR = ROOT/'experiments/laboratory_rs_2026-10-28/comparison/Tetracycline'
LABELS = ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_Tetracycline_bvbrc_laboratory.csv'

def amr_baseline(folder, split, seed):
    frame = pd.read_csv(folder/'amr_virulence_presence.tsv', sep='\t', dtype={'isolate_id':str}).set_index('isolate_id')
    labels = pd.read_csv(LABELS, dtype={'id':str}).set_index('id').iloc[:,0]
    x = [frame.loc[split[k]].to_numpy(dtype=float) for k in ['train','validation','test']]
    y = [labels.loc[split[k]].to_numpy(dtype=int) for k in ['train','validation','test']]
    ratio = float((y[0]==0).sum()/(y[0]==1).sum())
    best_loss = float('inf')
    for c in [.001,.01,.1,1,10]:
        model = LogisticRegression(C=c, solver='liblinear', class_weight={0:1,1:ratio}, max_iter=3000, random_state=seed)
        model.fit(x[0], y[0])
        loss = balanced_logloss(y[1], model.predict_proba(x[1])[:,1], ratio)
        if loss < best_loss:
            best, best_c, best_loss = model, c, loss
    p = best.predict_proba(x[2])[:,1]
    pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=y[2],probability=p)).to_csv(folder/'amr_only_test_predictions.csv',index=False)
    with (folder/'amr_only.pkl').open('wb') as f: pickle.dump(best,f)
    score = dict(antibiotic='Tetracycline', model='amr_only_logistic',**metrics(y[2],p))
    save(folder/'amr_only_metrics.json',dict(**score,C=best_c,validation_loss=best_loss))
    return score

def audit():
    p = pd.read_csv(PRIOR/'combined_amr_virulence_test_predictions.csv',dtype={'isolate_id':str}).set_index('isolate_id')
    p['prediction'] = (p.probability>.5).astype(int)
    p['group'] = np.where(p.laboratory_label==1,np.where(p.prediction==1,'TP','FN'),np.where(p.prediction==1,'FP','TN'))
    p.to_csv(OUT/'original_test_error_groups.csv')
    x = pd.read_csv(PRIOR/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
    vocab = pd.read_csv(PRIOR/'vocabulary.tsv',sep='\t')
    rows=[]
    for col in x:
        row=dict(canonical_gene_id=col)
        for group in ['FN','TP','FP','TN']:
            values=x.loc[p.index[p.group==group],col]
            row[group+'_present']=int(values.sum());row[group+'_n']=len(values)
            row[group+'_fraction']=float(values.mean())
        rows.append(row)
    table=vocab.merge(pd.DataFrame(rows),on='canonical_gene_id')
    table.to_csv(OUT/'gene_presence_by_error_group.csv',index=False)
    tet=table[table.gene_symbol.str.contains('tet',case=False,na=False)]
    tet.to_csv(OUT/'tet_gene_presence_by_error_group.csv',index=False)
    save(OUT/'original_error_summary.json',dict(counts=p.group.value_counts().to_dict(),tet_features=tet.gene_symbol.tolist(),
        interpretation='Descriptive post-test audit only; associations are not causal and do not select features for reruns.'))
    split=json.loads((PRIOR/'split.json').read_text())
    # Write baseline artifacts separately; historical completed folder stays unchanged.
    baseline=OUT/'original_split_amr_only';baseline.mkdir(exist_ok=True)
    for name in ['amr_virulence_presence.tsv','vocabulary.tsv']:
        (baseline/name).write_bytes((PRIOR/name).read_bytes())
    save(baseline/'split.json',split)
    amr_baseline(baseline,split,222)

def main():
    OUT.mkdir(exist_ok=True)
    started=time.monotonic()
    save(OUT/'manifest.json',dict(seeds=list(range(322,332)),protocol='10 repeated stratified 80/10/10 holdouts, not 10-fold CV',
        label_sha256=sha(LABELS),script_sha256=sha(__file__),selection='Validation only; fixed test threshold >0.5',
        caveats=['Exploratory follow-up after viewing original test results','Existing preselected unitigs reused; possible selection leakage','Transductive isolate graphs','Split-to-split SD is not a confidence interval']))
    audit()
    all_scores=[]
    for number,seed in enumerate(range(322,332),1):
        base=OUT/f'split_{number:02d}';base.mkdir(exist_ok=True)
        save(OUT/'progress.json',dict(status='running',split=number,total_splits=10,seed=seed,seconds=time.monotonic()-started))
        first=(ROOT/'scripts/train_laboratory_string_generated.py').read_text().replace("DRUGS=['Ceftriaxone','Ciprofloxacin','Gentamicin','Meropenem','Tetracycline','Tobramycin']","DRUGS=['Tetracycline']").replace('seed=222',f'seed={seed}').replace('dict(drugs=6,','dict(drugs=1,')
        second=(ROOT/'scripts/train_laboratory_combined_generated.py').read_text()
        second=second.replace("STRING = ROOT / 'experiments/laboratory_rs_2026-10-28/string_baselines'",f"STRING = ROOT / '{(base/'string_baselines').relative_to(ROOT).as_posix()}'\nDRUGS = ['Tetracycline']")
        second=second.replace('222',str(seed)).replace('assert len(records) == 36','assert len(records) == 6').replace('antibiotics=6','antibiotics=1')
        for name,source,dest in [('string',first,base/'string_baselines'),('combined',second,base/'comparison')]:
            # Runners live in scripts so their original ROOT resolution is preserved.
            runner=ROOT/f'scripts/tetracycline_split_{number:02d}_{name}_generated.py'
            compile(source,str(runner),'exec');runner.write_text(source)
            print('START',number,seed,name,flush=True)
            subprocess.run([sys.executable,'-u',str(runner),'--output',str(dest)],cwd=ROOT,check=True)
        folder=base/'comparison/Tetracycline'
        split=json.loads((folder/'split.json').read_text())
        scores=pd.read_csv(base/'comparison/metrics.csv').to_dict('records')
        scores.append(amr_baseline(folder,split,seed))
        for r in scores:r.update(split=number,seed=seed)
        all_scores.extend(scores)
        pd.DataFrame(all_scores).to_csv(OUT/'metrics.csv',index=False)
        summary=pd.DataFrame(all_scores).groupby('model')[['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']].agg(['mean','std'])
        summary.to_csv(OUT/'summary.csv')
        (OUT/'REPORT.md').write_text('# Tetracycline laboratory-label investigation\n\n10 repeated stratified holdouts, not 10-fold CV. Seven models share each split.\n\n'+summary.round(3).to_string()+'\n\nSD describes variation across overlapping splits, not a confidence interval. Existing unitig selection and transductive graph limitations remain. The original error analysis is descriptive and does not establish a biological mechanism.\n')
        print('SPLIT COMPLETE',number,flush=True)
    assert len(all_scores)==70
    save(OUT/'complete.json',dict(status='complete',seconds=time.monotonic()-started,rows=70,metrics_sha256=sha(OUT/'metrics.csv')))
    save(OUT/'progress.json',dict(status='complete',splits=10,models=7))
    print('INVESTIGATION COMPLETE',flush=True)

if __name__=='__main__':main()
