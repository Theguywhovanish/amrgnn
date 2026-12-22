"""Complete the seven-model laboratory-label CV using the existing exact folds."""
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import DRUGS, sha, save, metrics, balanced_logloss

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/'experiments/laboratory_10fold_baseline_combined'
OUT=ROOT/'experiments/laboratory_10fold_other_models'
LABELDIR=ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'
NEW=['combined_gnn','matched_zero_control','string_gnn','logistic','amr_only_logistic']

def baseline(drug,fold,folder):
    split=json.loads((folder/'split.json').read_text())
    x=pd.read_csv(folder/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
    y=pd.read_csv(LABELDIR/f'labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
    parts=[split[k] for k in ['train','validation','test']]
    xs=[x.loc[p].to_numpy(dtype=float) for p in parts];ys=[y.loc[p].to_numpy(dtype=int) for p in parts]
    ratio=float((ys[0]==0).sum()/(ys[0]==1).sum());best_loss=float('inf')
    for c in [.001,.01,.1,1,10]:
        model=LogisticRegression(C=c,solver='liblinear',class_weight={0:1,1:ratio},max_iter=3000,random_state=422+fold).fit(xs[0],ys[0])
        loss=balanced_logloss(ys[1],model.predict_proba(xs[1])[:,1],ratio)
        if loss<best_loss:best,best_c,best_loss=model,c,loss
    probs=best.predict_proba(xs[2])[:,1]
    with (folder/'amr_only.pkl').open('wb') as f:pickle.dump(best,f)
    pd.DataFrame(dict(isolate_id=parts[2],laboratory_label=ys[2],probability=probs)).to_csv(folder/'amr_only_test_predictions.csv',index=False)
    score=dict(antibiotic=drug,model='amr_only_logistic',**metrics(ys[2],probs))
    save(folder/'amr_only_selection.json',dict(C=best_c,validation_loss=best_loss))
    return score

def main():
    OUT.mkdir(exist_ok=True);started=time.monotonic()
    proof=json.loads((PRIOR/'complete.json').read_text())
    for name,expected in proof['outputs'].items():assert sha(PRIOR/name)==expected,name
    save(OUT/'manifest.json',dict(protocol='Same true ten folds and validation subsets as completed baseline/combined experiment',
        previous_receipt_sha256=sha(PRIOR/'complete.json'),new_models=NEW,script_sha256=sha(__file__),
        caveats=['Existing preselected unitigs reused; possible selection leakage','Transductive isolate graphs','Exploratory comparison after previous test inspection']))
    rows=[]
    for fold in range(1,11):
        base=OUT/f'fold_{fold:02d}';base.mkdir(exist_ok=True)
        old=PRIOR/f'fold_{fold:02d}'
        save(OUT/'progress.json',dict(status='running',fold=fold,total_folds=10,seconds=time.monotonic()-started))
        source=(ROOT/'scripts/train_laboratory_string_generated.py').read_text().replace('seed=222',f'seed={422+fold}')
        a=source.index('        local=np.arange(len(target));tr,hold=');b=source.index('        y=np.zeros',a)
        source=source[:a]+f"        predefined=json.loads((ROOT/'{(old/'splits').relative_to(ROOT).as_posix()}'/drug/'split.json').read_text())\n        train,val,test=[np.array([lookup[s] for s in predefined[k]]) for k in ['train','validation','test']]\n"+source[b:]
        runner=ROOT/f'scripts/laboratory_other_fold_{fold:02d}_string_generated.py'
        compile(source,str(runner),'exec');runner.write_text(source)
        print('START FOLD',fold,'STRING/logistic',flush=True)
        subprocess.run([sys.executable,'-u',str(runner),'--output',str(base/'string_baselines')],cwd=ROOT,check=True)
        source=(ROOT/f'scripts/laboratory_cv_fold_{fold:02d}_generated.py').read_text()
        source=source.replace("MODELS = ['genomic_gnn', 'combined_amr_virulence']","MODELS = ['combined_gnn', 'matched_zero_control']")
        source=source.replace('genomic baseline versus combined STRING + AMR/virulence','combined without supplement versus matched zero-input control')
        runner=ROOT/f'scripts/laboratory_other_fold_{fold:02d}_combined_generated.py'
        compile(source,str(runner),'exec');runner.write_text(source)
        print('START FOLD',fold,'combined/control',flush=True)
        subprocess.run([sys.executable,'-u',str(runner),'--output',str(base/'comparison')],cwd=ROOT,check=True)
        scores=pd.read_csv(base/'comparison/metrics.csv').to_dict('records')
        for drug in DRUGS:
            folder=base/'comparison'/drug
            assert json.loads((folder/'split.json').read_text())==json.loads((base/'string_baselines'/drug/'split.json').read_text())
            scores.extend(r for r in json.loads((base/'string_baselines'/drug/'metrics.json').read_text()) if r['model'] in ['string_gnn','logistic'])
            scores.append(baseline(drug,fold,folder))
            control=json.loads((folder/'training_summary.json').read_text())
            initial=next(r for r in control if r['model']=='matched_zero_control')['initial_parameter_sha256']
            previous=json.loads((old/'comparison'/drug/'training_summary.json').read_text())
            assert initial==next(r for r in previous if r['model']=='combined_amr_virulence')['initial_parameter_sha256']
        assert len(scores)==30
        for r in scores:r['fold']=fold
        rows.extend(scores);pd.DataFrame(rows).to_csv(OUT/'new_fold_metrics.csv',index=False)
        all_rows=pd.concat([pd.read_csv(PRIOR/'fold_metrics.csv'),pd.DataFrame(rows)],ignore_index=True)
        all_rows.to_csv(OUT/'all_model_fold_metrics.csv',index=False)
        summary=all_rows.groupby(['antibiotic','model'])[['auroc','pr_auc_ap','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']].agg(['mean','std'])
        summary.to_csv(OUT/'summary.csv')
        (OUT/'REPORT.md').write_text('# Seven-model laboratory-label 10-fold comparison\n\nSame test and validation assignments across all models. Original genomic and supplemented combined results reused from the verified completed experiment.\n\n'+summary.round(3).to_string()+'\n\nFold SD is descriptive, not a confidence interval. Pre-existing unitig selection and transductive graph limitations remain.\n')
        save(base/'complete.json',dict(status='complete',new_model_runs=30,matched_control_initialization_verified=True))
        print('FOLD COMPLETE',fold,flush=True)
    assert len(rows)==300 and len(all_rows)==420
    pooled=[]
    for drug in DRUGS:
        for name in NEW:
            predictions=[]
            for fold in range(1,11):
                base=OUT/f'fold_{fold:02d}'
                if name in ['string_gnn','logistic']:
                    p=pd.read_csv(base/'string_baselines'/drug/'test_predictions.csv',dtype={'isolate_id':str})
                    p=p.rename(columns={name+'_probability':'probability'})[['isolate_id','laboratory_label','probability']]
                else:
                    filename='amr_only_test_predictions.csv' if name=='amr_only_logistic' else name+'_test_predictions.csv'
                    p=pd.read_csv(base/'comparison'/drug/filename,dtype={'isolate_id':str})
                p['fold']=fold;predictions.append(p)
            p=pd.concat(predictions,ignore_index=True)
            labels=pd.read_csv(LABELDIR/f'labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            assert not p.isolate_id.duplicated().any() and set(p.isolate_id)==set(labels.index)
            assert np.array_equal(labels.loc[p.isolate_id].to_numpy(),p.laboratory_label.to_numpy())
            p.to_csv(OUT/f'{drug}_{name}_out_of_fold_predictions.csv',index=False)
            pooled.append(dict(antibiotic=drug,model=name,**metrics(p.laboratory_label.to_numpy(),p.probability.to_numpy())))
    pd.concat([pd.read_csv(PRIOR/'pooled_oof_metrics.csv'),pd.DataFrame(pooled)],ignore_index=True).to_csv(OUT/'all_model_pooled_oof_metrics.csv',index=False)
    save(OUT/'complete.json',dict(status='complete',seconds=time.monotonic()-started,total_model_runs=420,new_model_runs=300,
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['complete.json','training.log','training.stderr.log','progress.json','process_id.txt']}))
    save(OUT/'progress.json',dict(status='complete',folds=10,models=7,antibiotics=6))
    print('ALL SEVEN MODELS COMPLETE',flush=True)

if __name__=='__main__':main()
