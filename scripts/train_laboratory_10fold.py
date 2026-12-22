"""True stratified ten-fold laboratory-label comparison: genomic vs supplemented fusion."""
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from train_string_rs_exploratory import DRUGS, save, sha, metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/laboratory_10fold_baseline_combined'
LABELDIR=ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'
MODELS=['genomic_gnn','combined_amr_virulence']

def prepare():
    assignments=[]
    for drug in DRUGS:
        path=LABELDIR/f'labels_{drug}_bvbrc_laboratory.csv'
        frame=pd.read_csv(path,dtype={'id':str});y=frame[drug].to_numpy()
        tested=[]
        for fold,(development,test) in enumerate(StratifiedKFold(10,shuffle=True,random_state=422).split(frame,y),1):
            train,val=train_test_split(development,test_size=1/9,stratify=y[development],random_state=422+fold)
            assert not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
            split={k:frame.id.iloc[v].tolist() for k,v in [('train',train),('validation',val),('test',test)]}
            folder=OUT/f'fold_{fold:02d}/splits'/drug;folder.mkdir(parents=True,exist_ok=True)
            save(folder/'split.json',split)
            save(folder/'complete.json',dict(outputs={'split.json':sha(folder/'split.json')}))
            tested.extend(test.tolist())
            assignments.extend(dict(antibiotic=drug,isolate_id=frame.id.iloc[i],test_fold=fold) for i in test)
        assert sorted(tested)==list(range(len(frame)))
    pd.DataFrame(assignments).to_csv(OUT/'fold_assignments.csv',index=False)
    for fold in range(1,11):
        save(OUT/f'fold_{fold:02d}/splits/manifest.json',dict(label_checksums={d:sha(LABELDIR/f'labels_{d}_bvbrc_laboratory.csv') for d in DRUGS}))

def summarize():
    rows=[]
    for fold in range(1,11):
        path=OUT/f'fold_{fold:02d}/comparison/metrics.csv'
        if path.exists():
            frame=pd.read_csv(path);frame['fold']=fold;rows.extend(frame.to_dict('records'))
    df=pd.DataFrame(rows);df.to_csv(OUT/'fold_metrics.csv',index=False)
    summary=df.groupby(['antibiotic','model'])[['auroc','pr_auc_ap','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']].agg(['mean','std'])
    summary.to_csv(OUT/'summary.csv')
    return df,summary

def main():
    OUT.mkdir(exist_ok=True);started=time.monotonic()
    settings=dict(protocol='Stratified 10-fold; each isolate tested exactly once per antibiotic; development split into train/validation (~80/10/10 total)',
        outer_seed=422,models=MODELS,labels='BV-BRC Laboratory Method S=0 R=1; Intermediate/missing excluded',
        selection='Validation weighted logloss, early stopping; fixed >0.5 threshold; AMR vocabulary training isolates only',
        limitations=['Pre-existing unitig selection may leak phenotype information; not rebuilt within folds',
                    'SNP/FCGR isolate graphs transductive; held-out features visible, labels not used for training',
                    'Exploratory model comparison following prior test inspection; fold SD is not a confidence interval'],
        runner_sha256=sha(__file__),label_checksums={d:sha(LABELDIR/f'labels_{d}_bvbrc_laboratory.csv') for d in DRUGS})
    if (OUT/'manifest.json').exists():assert json.loads((OUT/'manifest.json').read_text())==settings
    save(OUT/'manifest.json',settings);prepare()
    source=(ROOT/'scripts/train_laboratory_combined_generated.py').read_text()
    for fold in range(1,11):
        base=OUT/f'fold_{fold:02d}'
        save(OUT/'progress.json',dict(status='running',fold=fold,total_folds=10,seconds=time.monotonic()-started))
        adapted=source.replace("STRING = ROOT / 'experiments/laboratory_rs_2026-10-28/string_baselines'",f"STRING = ROOT / '{(base/'splits').relative_to(ROOT).as_posix()}'")
        a=adapted.index('MODELS = [');b=adapted.index('\n',a)
        adapted=adapted[:a]+f'MODELS = {MODELS!r}'+adapted[b:]
        a=adapted.index('        previous_predictions =');b=adapted.index("        save(folder / 'manifest.json'",a)
        adapted=adapted[:a]+adapted[b:]
        adapted=adapted.replace("            if name == 'combined_amr_virulence':\n                assert control_initial == measured['initial_parameter_sha256']\n",'')
        adapted=adapted.replace("        scores.extend(r for r in json.loads((original / 'metrics.json').read_text()) if r['model'] in ['string_gnn', 'logistic'])\n",'')
        adapted=adapted.replace('assert len(scores) == 6','assert len(scores) == 2').replace('assert len(records) == 36','assert len(records) == 12').replace('models_per_antibiotic=6','models_per_antibiotic=2')
        adapted=adapted.replace('222',str(422+fold))
        # Replace inherited reporting text so every fold describes the actual two-model protocol.
        a=adapted.index('def report(');b=adapted.index('\ndef main():',a)
        adapted=adapted[:a]+'''def report(out, records, complete=False):
    df = pd.DataFrame(records)
    df.to_csv(out / 'metrics.csv', index=False)
    (out / 'REPORT.md').write_text('Laboratory-label true 10-fold comparison; genomic baseline versus combined STRING + AMR/virulence. See parent manifest for protocol and limitations.\\n' + df.to_string(index=False))

'''+adapted[b:]
        runner=ROOT/f'scripts/laboratory_cv_fold_{fold:02d}_generated.py'
        compile(adapted,str(runner),'exec');runner.write_text(adapted)
        print('START FOLD',fold,flush=True)
        subprocess.run([sys.executable,'-u',str(runner),'--output',str(base/'comparison')],cwd=ROOT,check=True)
        summarize();print('FOLD COMPLETE',fold,flush=True)
    df,summary=summarize();assert len(df)==120
    pooled=[]
    for drug in DRUGS:
        for model in MODELS:
            predictions=[]
            for fold in range(1,11):
                p=pd.read_csv(OUT/f'fold_{fold:02d}/comparison'/drug/f'{model}_test_predictions.csv',dtype={'isolate_id':str});p['fold']=fold;predictions.append(p)
            p=pd.concat(predictions,ignore_index=True)
            assert not p.isolate_id.duplicated().any()
            labels=pd.read_csv(LABELDIR/f'labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            assert set(p.isolate_id)==set(labels.index)
            assert np.array_equal(labels.loc[p.isolate_id].to_numpy(),p.laboratory_label.to_numpy())
            p.to_csv(OUT/f'{drug}_{model}_out_of_fold_predictions.csv',index=False)
            pooled.append(dict(antibiotic=drug,model=model,**metrics(p.laboratory_label.to_numpy(),p.probability.to_numpy())))
    pd.DataFrame(pooled).to_csv(OUT/'pooled_oof_metrics.csv',index=False)
    text='# Laboratory R/S: 10-fold baseline versus combined\n\n'+summary.round(3).to_string()+'\n\nPooled out-of-fold metrics are also saved separately. Fold SD is descriptive, not a confidence interval. Existing unitig selection, transductive graph, and exploratory evaluation limitations remain.\n'
    (OUT/'REPORT.md').write_text(text)
    save(OUT/'complete.json',dict(status='complete',seconds=time.monotonic()-started,folds=10,models=2,antibiotics=6,
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ['complete.json','training.log','training.stderr.log','progress.json','process_id.txt']}))
    save(OUT/'progress.json',dict(status='complete',folds=10,model_runs=120))
    print('TEN FOLD COMPARISON COMPLETE',flush=True)

if __name__=='__main__':main()
