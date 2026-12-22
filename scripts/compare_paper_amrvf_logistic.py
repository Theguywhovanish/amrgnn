"""Matched AMR/VF logistic vs completed Pyseer-unitig pipelines."""
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import ROOT,DRUGS,save,sha,metrics,balanced_logloss

SOURCE=ROOT/'experiments/paper_selected_combined'
OUT=ROOT/'experiments/paper_selected_amrvf_logistic'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic();rows=[]
    assert json.loads((SOURCE/'complete.json').read_text())['fits']==60
    save(OUT/'manifest.json',dict(protocol='Identical 60 splits and train-only AMR/VF presence matrices as paper_selected_combined',
        selection='C=.001,.01,.1,1,10 by validation class-weighted logloss; fixed test >.5',
        model='L2 logistic regression, liblinear, max_iter3000, class_weight R=S/R',source_sha256=sha(__file__)))
    for number in range(1,11):
        for drug in DRUGS:
            source=SOURCE/f'split_{number:02d}'/drug;folder=OUT/f'split_{number:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            split=json.loads((source/'split.json').read_text())
            frame=pd.read_csv(source/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
            labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            parts=[split[k] for k in ['train','validation','test']]
            xs=[frame.loc[p].to_numpy(dtype=float) for p in parts];ys=[labels.loc[p].to_numpy(dtype=int) for p in parts]
            ratio=float((ys[0]==0).sum()/(ys[0]==1).sum());best_loss=float('inf')
            for c in [.001,.01,.1,1,10]:
                model=LogisticRegression(C=c,solver='liblinear',max_iter=3000,class_weight={0:1,1:ratio},random_state=522+number-1).fit(xs[0],ys[0])
                loss=balanced_logloss(ys[1],model.predict_proba(xs[1])[:,1],ratio)
                if loss<best_loss:best,best_c,best_loss=model,c,loss
            p=best.predict_proba(xs[2])[:,1]
            previous=pd.read_csv(source/'test_predictions.csv',dtype={'isolate_id':str})
            assert previous.isolate_id.tolist()==parts[2] and np.array_equal(previous.laboratory_label.to_numpy(),ys[2])
            score=dict(antibiotic=drug,split=number,model='amrvf_logistic',**metrics(ys[2],p));rows.append(score)
            pd.DataFrame(dict(isolate_id=parts[2],laboratory_label=ys[2],probability=p)).to_csv(folder/'test_predictions.csv',index=False)
            with (folder/'model.pkl').open('wb') as f:pickle.dump(best,f)
            save(folder/'selection.json',dict(C=best_c,validation_loss=best_loss,source_matrix_sha256=sha(source/'amr_virulence_presence.tsv'),source_split_sha256=sha(source/'split.json')))
            print('COMPLETE',len(rows),drug,number,round(score['auroc'],4),flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'metrics.csv',index=False)
    combined=pd.read_csv(SOURCE/'metrics.csv');original=pd.read_csv(ROOT/'experiments/paper_selected_original_gnn/metrics.csv')
    all_scores=pd.concat([df,combined,original],ignore_index=True)
    all_scores.to_csv(OUT/'all_pipeline_metrics.csv',index=False)
    columns=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']
    summary=all_scores.groupby(['antibiotic','model'])[columns].agg(['mean','std']);summary.to_csv(OUT/'summary.csv')
    pairs=combined.merge(df,on=['antibiotic','split'],suffixes=('_combined','_logistic'),validate='one_to_one')
    delta=pairs[['antibiotic','split']].copy()
    for column in columns:delta[column+'_combined_minus_logistic']=pairs[column+'_combined']-pairs[column+'_logistic']
    delta.to_csv(OUT/'paired_differences.csv',index=False)
    (OUT/'REPORT.md').write_text('# Matched pipeline comparison\n\nAll three pipelines use identical ten random splits per antibiotic and laboratory R/S labels. Logistic and combined share exactly the same training-only AMR/VF matrices. Logistic C chosen by validation only.\n\n'+summary.round(3).to_string()+'\n\nFold/split SD is descriptive, not a confidence interval. These are overlapping random holdouts. Training schedules and architectures differ. Transductive graph and exploratory follow-up limitations remain.\n')
    save(OUT/'complete.json',dict(status='complete',fits=60,seconds=time.monotonic()-start,paired_test_ids_and_labels_verified=True,metrics_sha256=sha(OUT/'metrics.csv')))
    print('MATCHED COMPARISON COMPLETE',flush=True)

if __name__=='__main__':main()
