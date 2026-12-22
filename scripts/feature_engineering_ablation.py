"""Train-only accession/category and conservative gene-symbol feature ablations."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import ROOT,DRUGS,save,sha,metrics,balanced_logloss

SOURCE=ROOT/'experiments/paper_selected_combined'
OUT=ROOT/'experiments/feature_engineering_amr_vf'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic();scores=[];qcs=[]
    save(OUT/'manifest.json',dict(protocol='Same 60 saved random splits; L2 logistic; C .001,.01,.1,1,10 selected by validation weighted logloss only',
        variants='AMR / VIRULENCE / BOTH at accession and gene-symbol resolutions',
        grouping='OR across accessions with identical category and a single exact nonempty gene symbol; ambiguous/missing symbols retain accession-specific identity',
        caveats=['Symbol grouping is not validated biological gene-family grouping','Vocabulary and symbol mappings are inherited from training-only annotations','Exploratory follow-up after prior test inspection; split SD not confidence intervals'],script_sha256=sha(__file__)))
    for number in range(1,11):
        for drug in DRUGS:
            source=SOURCE/f'split_{number:02d}'/drug;folder=OUT/f'split_{number:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            split=json.loads((source/'split.json').read_text())
            frame=pd.read_csv(source/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
            vocab=pd.read_csv(source/'vocabulary.tsv',sep='\t',keep_default_na=False).set_index('canonical_gene_id').loc[frame.columns]
            labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            y=[labels.loc[split[k]].to_numpy(dtype=int) for k in ['train','validation','test']]
            ratio=float((y[0]==0).sum()/(y[0]==1).sum())
            mapping=[]
            for ident,row in vocab.iterrows():
                symbol=row.gene_symbol.strip()
                group='symbol:'+row.category+':'+symbol if symbol and ';' not in symbol else 'accession:'+ident
                mapping.append(dict(accession=ident,category=row.category,gene_symbol=symbol,group=group))
            mapping=pd.DataFrame(mapping);mapping.to_csv(folder/'group_mapping.tsv',sep='\t',index=False)
            for category in ['AMR','VIRULENCE','BOTH']:
                mask=np.array([category=='BOTH' or category in c.split(';') for c in vocab.category])
                subset=frame.loc[:,mask];selected_mapping=mapping.loc[mask]
                for resolution in ['accession','symbol']:
                    name=category.lower()+'_'+resolution
                    if resolution=='symbol':
                        grouped={}
                        for group,part in selected_mapping.groupby('group',sort=True):
                            grouped[group]=subset[part.accession.tolist()].max(axis=1)
                        x=pd.DataFrame(grouped,index=frame.index)
                    else:x=subset
                    assert x.shape[1]>0
                    xs=[x.loc[split[k]].to_numpy(dtype=float) for k in ['train','validation','test']]
                    best_loss=float('inf')
                    for c in [.001,.01,.1,1,10]:
                        model=LogisticRegression(C=c,solver='liblinear',max_iter=3000,class_weight={0:1,1:ratio},random_state=521+number).fit(xs[0],y[0])
                        loss=balanced_logloss(y[1],model.predict_proba(xs[1])[:,1],ratio)
                        if loss<best_loss:best,best_c,best_loss=model,c,loss
                    p=best.predict_proba(xs[2])[:,1]
                    score=dict(antibiotic=drug,split=number,features=name,n_features=x.shape[1],C=best_c,validation_loss=best_loss,**metrics(y[2],p));scores.append(score)
                    pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=y[2],probability=p)).to_csv(folder/(name+'_test_predictions.csv'),index=False)
                    pd.DataFrame(dict(feature=x.columns,coefficient=best.coef_[0])).to_csv(folder/(name+'_coefficients.csv'),index=False)
                    if name=='both_accession':
                        prior=pd.read_csv(ROOT/f'experiments/paper_selected_amrvf_logistic/split_{number:02d}'/drug/'test_predictions.csv',dtype={'isolate_id':str})
                        assert prior.isolate_id.tolist()==split['test'] and np.allclose(prior.probability,p,atol=1e-10)
            qcs.append(dict(antibiotic=drug,split=number,matrix_sha256=sha(source/'amr_virulence_presence.tsv'),vocabulary_sha256=sha(source/'vocabulary.tsv'),split_sha256=sha(source/'split.json')))
            pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
            save(OUT/'progress.json',dict(status='running',completed=len(scores),total=360))
            print('COMPLETE',number,drug,'fits',len(scores),flush=True)
    df=pd.DataFrame(scores);summary=df.groupby(['antibiotic','features'])[['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','n_features']].agg(['mean','std'])
    summary.to_csv(OUT/'summary.csv');pd.DataFrame(qcs).to_csv(OUT/'source_checksums.csv',index=False)
    (OUT/'REPORT.md').write_text('# AMR/VF feature engineering ablation\n\n360 logistic fits on identical ten saved random splits per antibiotic; validation-only C selection. Existing AMR+VF accession baseline reproduced numerically for all60 splits.\n\n'+summary.round(3).to_string()+'\n\nExact symbol grouping is exploratory and not a validated family ontology. Missing/ambiguous names retain accession features. Features and mappings derive from training-only annotation vocabulary. Overlapping holdouts; SD not confidence interval. Test results are exploratory.\n')
    save(OUT/'complete.json',dict(status='complete',fits=360,seconds=time.monotonic()-start,baseline_parity_verified=True,metrics_sha256=sha(OUT/'metrics.csv')))
    save(OUT/'progress.json',dict(status='complete',completed=360,total=360))

if __name__=='__main__':main()
