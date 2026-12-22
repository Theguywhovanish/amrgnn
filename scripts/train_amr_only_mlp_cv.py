"""AMR-only MLP ablation on existing laboratory ten-fold splits."""
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_string_rs_exploratory import ROOT, DRUGS, sha, save, metrics, balanced_logloss

PRIOR=ROOT/'experiments/laboratory_10fold_other_models'
OUT=ROOT/'experiments/laboratory_10fold_amr_only_mlp'

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);start=time.monotonic()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    receipt=json.loads((PRIOR/'complete.json').read_text())
    for name,expected in receipt['outputs'].items():assert sha(PRIOR/name)==expected,name
    save(OUT/'manifest.json',dict(architecture='Linear(features,32,bias=False), ReLU, Dropout(.3), Linear(32,32), ReLU, Dropout(.3), Linear(32,1)',
        protocol='Same ten folds, training-only vocabularies, validation early stopping; fixed test >.5',
        optimizer='Adam lr=.001 weight_decay=.0001, batch32, clip5, max100 epochs patience15',
        selection='No architecture search; exploratory ablation after previous test inspection',
        source_receipt_sha256=sha(PRIOR/'complete.json'),script_sha256=sha(__file__),device=str(device)))
    rows=[]
    for fold in range(1,11):
        for drug in DRUGS:
            source=PRIOR/f'fold_{fold:02d}/comparison'/drug
            folder=OUT/f'fold_{fold:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            split=json.loads((source/'split.json').read_text())
            x=pd.read_csv(source/'amr_virulence_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
            labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}).set_index('id')[drug]
            xs=[torch.tensor(x.loc[split[k]].to_numpy(dtype=np.float32),device=device) for k in ['train','validation','test']]
            ys=[labels.loc[split[k]].to_numpy(dtype=np.float32) for k in ['train','validation','test']]
            ratio=float((ys[0]==0).sum()/(ys[0]==1).sum());truth=torch.tensor(ys[0],device=device)
            torch.manual_seed(422+fold);np.random.seed(422+fold)
            model=nn.Sequential(nn.Linear(x.shape[1],32,bias=False),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,1)).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
            criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio,device=device))
            best=float('inf');stale=0;history=[]
            for epoch in range(1,101):
                model.train();total=0.
                for block in torch.tensor(np.random.permutation(len(xs[0])),device=device).split(32):
                    optimizer.zero_grad(set_to_none=True);loss=criterion(model(xs[0][block]).flatten(),truth[block])
                    assert torch.isfinite(loss)
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();total+=loss.item()*len(block)
                model.eval()
                with torch.no_grad():vp=model(xs[1]).flatten().sigmoid().cpu().numpy()
                vl=balanced_logloss(ys[1],vp,ratio)
                history.append(dict(epoch=epoch,train_loss=total/len(xs[0]),validation_loss=vl))
                if vl<best-.00001:
                    best=vl;stale=0;best_epoch=epoch
                    torch.save(model.state_dict(),folder/'best.pt')
                else:stale+=1
                if stale>=15:break
            model.load_state_dict(torch.load(folder/'best.pt',weights_only=True,map_location=device));model.eval()
            with torch.no_grad():
                reloaded=balanced_logloss(ys[1],model(xs[1]).flatten().sigmoid().cpu().numpy(),ratio)
                assert abs(reloaded-best)<.0001
                p=model(xs[2]).flatten().sigmoid().cpu().numpy()
            score=dict(antibiotic=drug,model='amr_only_mlp',fold=fold,**metrics(ys[2],p));rows.append(score)
            pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=ys[2].astype(int),probability=p)).to_csv(folder/'test_predictions.csv',index=False)
            save(folder/'history.json',history);save(folder/'split.json',split)
            save(folder/'manifest.json',dict(features=x.shape[1],best_epoch=best_epoch,validation_loss=best,
                source_matrix_sha256=sha(source/'amr_virulence_presence.tsv'),source_vocabulary_sha256=sha(source/'vocabulary.tsv')))
            pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
            save(OUT/'progress.json',dict(status='running',completed=len(rows),total=60,fold=fold,drug=drug,seconds=time.monotonic()-start))
            print('COMPLETE',len(rows),drug,'fold',fold,'AUROC',round(score['auroc'],4),flush=True)
    prior=pd.read_csv(PRIOR/'all_model_fold_metrics.csv')
    comparison=pd.concat([prior,pd.DataFrame(rows)],ignore_index=True)
    comparison.to_csv(OUT/'all_model_fold_metrics.csv',index=False)
    summary=comparison.groupby(['antibiotic','model'])[['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity']].agg(['mean','std'])
    summary.to_csv(OUT/'summary.csv')
    focus=summary.loc[(slice(None),['amr_only_mlp','amr_only_logistic','combined_amr_virulence']),:]
    (OUT/'REPORT.md').write_text('# AMR-only neural network ablation\n\nIdentical features and folds to AMR-only logistic; validation-only early stopping. Fixed MLP architecture, no tuning search. Exploratory analysis; fold SD is descriptive.\n\n'+focus.round(3).to_string()+'\n')
    save(OUT/'complete.json',dict(status='complete',runs=60,seconds=time.monotonic()-start,metrics_sha256=sha(OUT/'metrics.csv')))
    save(OUT/'progress.json',dict(status='complete',completed=60,total=60))
    print('ALL MLP RUNS COMPLETE',flush=True)

if __name__=='__main__':main()
