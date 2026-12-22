"""Quality, copy-detection and AMR class ablations; mutation availability audit."""
import csv
import json
import time
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import ROOT,DRUGS,sha,save,metrics,balanced_logloss

OUT=ROOT/'experiments/feature_engineering_extended'
SOURCE=ROOT/'experiments/paper_selected_combined'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic();calls={};classes={};audit=Counter();status=pd.read_csv(ROOT/'experiments/gene_string_full/processing_status.tsv',sep='\t',dtype=str,keep_default_na=False)
    for _,entry in status.iterrows():
        folder=ROOT/entry.folder.replace('\\','/').removeprefix('/work/')
        with (folder/'gene_calls.tsv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f,delimiter='\t'))
        audit.update(r['call_type'] for r in rows)
        calls[entry.isolate_id]=[r for r in rows if r['call_type']=='gene' and r['status']=='detected_integrity_unverified' and r['category'] in ['AMR','VIRULENCE'] and r['canonical_gene_id']]
        with (folder/'amrfinder.tsv').open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f,delimiter='\t'))
        classes[entry.isolate_id]={r['Class'] for r in raw if r['Element type']=='AMR' and r['Element subtype']=='AMR' and r['Class']}
    save(OUT/'annotation_audit.json',dict(call_types=dict(audit),mutation_catalogue_enabled=False,
        note='Original species-specific mutation calling disabled; mutation ablation not valid without new annotation.',
        identity_coverage='Stored annotation confidence; not expression or functional activity',copy_count='Distinct detected CDS identifiers, not validated genomic copy number'))
    results=[]
    for split_no in range(1,11):
        for drug in DRUGS:
            source=SOURCE/f'split_{split_no:02d}'/drug;folder=OUT/f'split_{split_no:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            split=json.loads((source/'split.json').read_text());frame=pd.read_csv(source/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
            vocab=pd.read_csv(source/'vocabulary.tsv',sep='\t',keep_default_na=False).set_index('canonical_gene_id').loc[frame.columns]
            amr=frame.loc[:,vocab.category.map(lambda c:'AMR' in c.split(';'))]
            ids=frame.index.tolist();columns=amr.columns.tolist();lookup={g:i for i,g in enumerate(columns)}
            identity=np.zeros(amr.shape);coverage=np.zeros(amr.shape);identity_known=np.zeros(amr.shape);coverage_known=np.zeros(amr.shape);counts=np.zeros(amr.shape)
            for i,ident in enumerate(ids):
                loci={}
                for r in calls[ident]:
                    g=r['canonical_gene_id']
                    if g not in lookup:continue
                    j=lookup[g];loci.setdefault(g,set()).add(r['local_gene_id'] or (r['contig'],r['start'],r['end']))
                    for field,array,known in [('identity',identity,identity_known),('coverage',coverage,coverage_known)]:
                        try:value=float(r[field])/100
                        except (ValueError,TypeError):continue
                        if np.isfinite(value):array[i,j]=max(array[i,j],value);known[i,j]=1
                for g,locus in loci.items():counts[i,lookup[g]]=len(locus)
            class_vocab=sorted(set().union(*(classes[s] for s in split['train'])))
            class_matrix=np.array([[float(c in classes[s]) for c in class_vocab] for s in ids])
            variants={'amr_presence':amr.to_numpy(),
                'amr_quality':np.concatenate([amr.to_numpy(),identity,coverage,identity_known,coverage_known],axis=1),
                'amr_detection_counts':np.concatenate([amr.to_numpy(),np.log1p(counts)],axis=1),
                'amr_plus_class':np.concatenate([amr.to_numpy(),class_matrix],axis=1),
                'amr_quality_counts_class':np.concatenate([amr.to_numpy(),identity,coverage,identity_known,coverage_known,np.log1p(counts),class_matrix],axis=1)}
            labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            positions=[[ids.index(s) for s in split[k]] for k in ['train','validation','test']];ys=[labels.loc[split[k]].to_numpy(dtype=int) for k in ['train','validation','test']]
            ratio=float((ys[0]==0).sum()/(ys[0]==1).sum())
            save(folder/'feature_schema.json',dict(accessions=columns,antibiotic_classes=class_vocab,source_matrix_sha256=sha(source/'amr_virulence_presence.tsv')))
            for name,x in variants.items():
                xs=[x[p] for p in positions];best_loss=float('inf')
                for c in [.001,.01,.1,1,10]:
                    model=LogisticRegression(C=c,solver='liblinear',class_weight={0:1,1:ratio},max_iter=3000,random_state=521+split_no).fit(xs[0],ys[0])
                    loss=balanced_logloss(ys[1],model.predict_proba(xs[1])[:,1],ratio)
                    if loss<best_loss:best,best_c,best_loss=model,c,loss
                p=best.predict_proba(xs[2])[:,1]
                results.append(dict(antibiotic=drug,split=split_no,features=name,n_features=x.shape[1],C=best_c,**metrics(ys[2],p)))
                pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=ys[2],probability=p)).to_csv(folder/(name+'_predictions.csv'),index=False)
            pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False)
            print('COMPLETE',split_no,drug,len(results),flush=True)
    df=pd.DataFrame(results);summary=df.groupby(['antibiotic','features'])[['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity']].agg(['mean','std']);summary.to_csv(OUT/'summary.csv')
    (OUT/'REPORT.md').write_text('# Extended AMR feature engineering\n\nSame60 random splits; training-only accession and antibiotic-class vocabularies. L2 logistic C selected by validation only. Confidence is annotation alignment quality, counts are detected loci, not expression or validated copy number. Missingness indicators accompany quality values. No species mutation experiment: catalogue was disabled.\n\n'+summary.round(3).to_string()+'\n\nExploratory follow-up; SD over overlapping splits is not a confidence interval.\n')
    save(OUT/'complete.json',dict(status='complete',fits=300,seconds=time.monotonic()-start,metrics_sha256=sha(OUT/'metrics.csv')))

if __name__=='__main__':main()
