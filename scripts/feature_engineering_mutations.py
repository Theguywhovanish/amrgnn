"""Matched mutation feature ablation with training-only mutation vocabulary."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from train_string_rs_exploratory import ROOT,DRUGS,save,sha,metrics,balanced_logloss

SOURCE=ROOT/'experiments/paper_selected_combined'
ANNOT=ROOT/'experiments/species_mutation_annotation'
OUT=ROOT/'experiments/feature_engineering_mutations'

def main(verify_baseline=True):
    OUT.mkdir(exist_ok=True);start=time.monotonic();scores=[]
    assert json.loads((ANNOT/'complete.json').read_text())['isolates']==1667
    calls=pd.read_csv(ANNOT/'mutation_calls.tsv',sep='\t',dtype=str,keep_default_na=False)
    lookup=calls.groupby('isolate_id')['Gene symbol'].agg(set).to_dict()
    metadata=calls[['Gene symbol','Class','Subclass','Sequence name']].drop_duplicates()
    metadata.to_csv(OUT/'mutation_annotation_metadata.tsv',sep='\t',index=False)
    save(OUT/'manifest.json',dict(protocol='Same60 saved random splits; three feature sets; L2 logistic C grid .001,.01,.1,1,10; validation weighted logloss; threshold>.5',
        mutation_encoding='Detected symbol=1, no reported call=0; no-call is not confirmed wild type. Vocabulary training isolates only.',
        scope='All reported mutations as candidate predictors, not rule-based R/S calls; catalogue drug annotations retained, not assumed transferable between antibiotics',
        comparison='Original accepted AMR gene matrix retained unchanged; new annotation contributes mutation symbols only',
        annotation_sha256=sha(ANNOT/'mutation_calls.tsv'),script_sha256=sha(__file__)))
    for number in range(1,11):
        for drug in DRUGS:
            source=SOURCE/f'split_{number:02d}'/drug;folder=OUT/f'split_{number:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            split=json.loads((source/'split.json').read_text())
            frame=pd.read_csv(source/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
            vocab=pd.read_csv(source/'vocabulary.tsv',sep='\t',keep_default_na=False).set_index('canonical_gene_id').loc[frame.columns]
            amr=frame.loc[:,vocab.category.map(lambda s:'AMR' in s.split(';'))]
            ids=frame.index.tolist();mutation_vocab=sorted(set().union(*(lookup.get(s,set()) for s in split['train'])))
            mutation=np.array([[float(g in lookup.get(s,set())) for g in mutation_vocab] for s in ids])
            save(folder/'feature_schema.json',dict(amr_accessions=amr.columns.tolist(),mutation_symbols=mutation_vocab,
                source_matrix_sha256=sha(source/'amr_virulence_presence.tsv'),source_split_sha256=sha(source/'split.json')))
            labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            positions=[[ids.index(s) for s in split[k]] for k in ['train','validation','test']]
            ys=[labels.loc[split[k]].to_numpy(dtype=int) for k in ['train','validation','test']]
            ratio=float((ys[0]==0).sum()/(ys[0]==1).sum())
            variants={'amr_presence':amr.to_numpy(),'mutations_only':mutation,'amr_plus_mutations':np.concatenate([amr.to_numpy(),mutation],axis=1)}
            for name,x in variants.items():
                xs=[x[p] for p in positions];best_loss=float('inf')
                for c in [.001,.01,.1,1,10]:
                    model=LogisticRegression(C=c,solver='liblinear',max_iter=3000,class_weight={0:1,1:ratio},random_state=521+number).fit(xs[0],ys[0])
                    loss=balanced_logloss(ys[1],model.predict_proba(xs[1])[:,1],ratio)
                    if loss<best_loss:best,best_c,best_loss=model,c,loss
                p=best.predict_proba(xs[2])[:,1]
                scores.append(dict(antibiotic=drug,split=number,features=name,n_features=x.shape[1],C=best_c,**metrics(ys[2],p)))
                pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=ys[2],probability=p)).to_csv(folder/(name+'_predictions.csv'),index=False)
                names=amr.columns.tolist() if name=='amr_presence' else ['mutation:'+s for s in mutation_vocab] if name=='mutations_only' else amr.columns.tolist()+['mutation:'+s for s in mutation_vocab]
                pd.DataFrame(dict(feature=names,coefficient=best.coef_[0])).to_csv(folder/(name+'_coefficients.csv'),index=False)
                if name=='amr_presence' and verify_baseline:
                    prior=pd.read_csv(ROOT/f'experiments/feature_engineering_extended/split_{number:02d}'/drug/'amr_presence_predictions.csv')
                    assert np.allclose(prior.probability,p,atol=1e-10)
            print('COMPLETE',number,drug,len(scores),flush=True)
    df=pd.DataFrame(scores);df.to_csv(OUT/'metrics.csv',index=False)
    summary=df.groupby(['antibiotic','features'])[['auroc','pr_auc_ap','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']].agg(['mean','std']);summary.to_csv(OUT/'summary.csv')
    a=df[df.features=='amr_presence'];b=df[df.features=='amr_plus_mutations'];pairs=a.merge(b,on=['antibiotic','split'],suffixes=('_baseline','_mutations'),validate='one_to_one')
    for key in ['auroc','balanced_accuracy','resistant_f1']:pairs[key+'_delta']=pairs[key+'_mutations']-pairs[key+'_baseline']
    pairs.to_csv(OUT/'paired_comparison.csv',index=False)
    (OUT/'REPORT.md').write_text('# Mutation feature ablation\n\nTen stratified random 80/10/10 holdouts per antibiotic and original accepted AMR features; training-only mutation vocabularies; validation-only C selection. '+('Baseline reproduced numerically. ' if verify_baseline else 'New antibiotic baselines fitted on matched splits. ')+'All catalogue mutations considered predictors; annotated drug associations retained separately. No-call is not confirmed wild type.\n\n'+summary.round(3).to_string()+'\n\nExploratory follow-up after prior test inspection; SD over overlapping splits is not a confidence interval.\n')
    save(OUT/'complete.json',dict(status='complete',fits=len(scores),seconds=time.monotonic()-start,baseline_parity_verified=verify_baseline,metrics_sha256=sha(OUT/'metrics.csv')))

if __name__=='__main__':main()
