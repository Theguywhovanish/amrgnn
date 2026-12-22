"""Exploratory derived-label R/S comparison: logistic regression vs STRING GNN.

One identical stratified 80/10/10 split per drug. Labels are historical binary
CSV labels derived from Predicted MIC, not verified clinical AST measurements.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, log_loss)

ROOT=Path(__file__).resolve().parents[1]
CONTEXT=ROOT/'experiments/gene_string_full/context'
DRUGS=['Ceftriaxone','Ciprofloxacin','Gentamicin','Meropenem','Tetracycline','Tobramycin']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def save(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

class GeneGNN(nn.Module):
    def __init__(self,genes,adj,hidden=32):
        super().__init__()
        self.register_buffer('adj',adj)
        self.identity=nn.Parameter(torch.randn(genes,hidden)*0.02)
        self.input=nn.Linear(2,hidden)
        self.layers=nn.ModuleList([nn.Linear(hidden,hidden),nn.Linear(hidden,hidden)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden),nn.LayerNorm(hidden)])
        self.pool=nn.Parameter(torch.randn(genes)/math.sqrt(genes))
        self.dropout=nn.Dropout(0.3)
        self.head=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Dropout(0.3),nn.Linear(hidden,1))

    def forward(self,x):
        h=self.input(x)+x[:,:,0,None]*self.identity[None]
        b,g,d=h.shape
        for layer,norm in zip(self.layers,self.norms):
            flat=h.permute(1,0,2).reshape(g,b*d)
            agg=torch.sparse.mm(self.adj,flat).reshape(g,b,d).permute(1,0,2)
            h=self.dropout(torch.relu(norm(layer(agg))))
        pooled=torch.einsum('bgh,g->bh',h,self.pool)
        return self.head(pooled).squeeze(-1)

def metrics(y,p):
    pred=(p>0.5).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(auroc=float(roc_auc_score(y,p)),pr_auc_ap=float(average_precision_score(y,p)),
        accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        resistant_precision=float(precision_score(y,pred,zero_division=0)),
        resistant_recall=float(recall_score(y,pred,zero_division=0)),specificity=tn/(tn+fp),
        resistant_f1=float(f1_score(y,pred,zero_division=0)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
        mcc=float(matthews_corrcoef(y,pred)),tn=tn,fp=fp,fn=fn,tp=tp,test_n=len(y))

def balanced_logloss(y,p,ratio):
    return float(log_loss(y,p,sample_weight=np.where(y==1,ratio,1),labels=[0,1]))

@torch.no_grad()
def probabilities(model,x,indices,device):
    model.eval();out=[]
    for block in torch.as_tensor(indices).split(32):
        out.append(torch.sigmoid(model(x[block].to(device))).cpu().numpy())
    return np.concatenate(out)

def load_inputs(device):
    receipt=json.loads((CONTEXT/'complete.json').read_text())
    for name,expected in receipt['outputs'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Feature checksum mismatch: '+name)
    nodes=pd.read_csv(CONTEXT/'nodes.tsv',sep='\t',dtype={'string_id':str})
    genes=nodes.string_id.tolist()
    frame=pd.read_csv(CONTEXT/'gene_presence.tsv',sep='\t',dtype={'isolate_id':str}).set_index('isolate_id')
    if frame.index.has_duplicates or frame.columns.tolist()!=genes:
        raise RuntimeError('Node or isolate order mismatch')
    raw=frame.to_numpy(dtype=np.float32);known=np.isfinite(raw)
    if not np.isin(raw[known],[0,1]).all() or (~known).all(axis=1).any():
        raise RuntimeError('Invalid/incomplete input presence matrix')
    # [value, observed] encodes NA=[0,0], absent=[0,1], present=[1,1].
    features=np.stack([np.nan_to_num(raw,nan=0),known.astype(np.float32)],axis=-1)
    x=torch.from_numpy(features)
    edge=pd.read_csv(CONTEXT/'edges.tsv',sep='\t')
    index={gene:i for i,gene in enumerate(genes)}
    a=np.array([index[g] for g in edge.source]);b=np.array([index[g] for g in edge.target])
    src=np.concatenate([a,b,np.arange(len(genes))]);dst=np.concatenate([b,a,np.arange(len(genes))])
    weights=np.concatenate([edge.weight.to_numpy(),edge.weight.to_numpy(),np.ones(len(genes))])
    degree=np.bincount(dst,weights=weights,minlength=len(genes))
    weights=weights/np.sqrt(degree[src]*degree[dst])
    adj=torch.sparse_coo_tensor(torch.tensor(np.stack([dst,src])),torch.tensor(weights,dtype=torch.float32),
        (len(genes),len(genes)),check_invariants=True).coalesce().to(device)
    return frame.index.tolist(),x,adj

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='experiments/string_rs_exploratory')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--smoke',action='store_true',help='Two epochs on first drug, validation only, no test scoring')
    args=parser.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    settings=dict(label_source='BV-BRC laboratory-reported R/S; Intermediate and missing excluded; CLSI 2017',
        protocol='one stratified 80/10/10 holdout per drug; shared across compared models',seed=222,
        missingness='two channels: NA=[0,0], absent=[0,1], present=[1,1]',
        epochs=2 if args.smoke else args.epochs,patience=15,batch_size=32,hidden=32,dropout=0.3,
        gnn='two weighted symmetric-normalized GCN layers with self-loops, learned node identity and weighted pooling',
        logistic_C_grid=[0.001,0.01,0.1,1,10],selection='validation class-weighted log loss only',
        threshold=0.5,device=str(device),torch=torch.__version__,smoke=args.smoke,
        script_sha256=sha(__file__),feature_receipt_sha256=sha(CONTEXT/'complete.json'))
    for drug in DRUGS:
        path=ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'/f'labels_{drug}_bvbrc_laboratory.csv'
        settings.setdefault('label_checksums',{})[drug]=sha(path)
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=settings:
        raise RuntimeError('Run settings changed; use a new output directory')
    save(out/'manifest.json',settings)
    print('Loading verified full-cohort features on',device,flush=True)
    ids,x,adj=load_inputs(device);lookup={ident:i for i,ident in enumerate(ids)}
    flat=x.numpy().reshape(len(ids),-1)
    all_metrics=[]
    for drug in DRUGS[:1] if args.smoke else DRUGS:
        folder=out/drug;folder.mkdir(exist_ok=True)
        if (folder/'complete.json').exists():
            completed=json.loads((folder/'complete.json').read_text())
            for name,expected in completed['outputs'].items():
                if sha(folder/name)!=expected:raise RuntimeError('Completed experiment changed')
            all_metrics.extend(json.loads((folder/'metrics.json').read_text()));continue
        start=time.monotonic();seed=222
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if device.type=='cuda':torch.cuda.manual_seed_all(seed)
        labels=pd.read_csv(ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'/f'labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str})
        if labels.id.duplicated().any() or not set(labels.id)<=set(ids):raise RuntimeError('Invalid label IDs')
        positions=np.array([lookup[i] for i in labels.id]);target=labels.iloc[:,1].to_numpy(dtype=np.int64)
        if not np.isin(target,[0,1]).all():raise RuntimeError('Invalid labels')
        local=np.arange(len(target));tr,hold=train_test_split(local,test_size=0.2,stratify=target,random_state=seed)
        va,te=train_test_split(hold,test_size=0.5,stratify=target[hold],random_state=seed+1)
        train,val,test=positions[tr],positions[va],positions[te]
        y=np.zeros(len(ids),dtype=np.float32);y[positions]=target
        ratio=float((y[train]==0).sum()/(y[train]==1).sum())
        save(folder/'split.json',{name:[ids[i] for i in ind] for name,ind in [('train',train),('validation',val),('test',test)]})
        print(drug,'train/validation/test',len(train),len(val),len(test),'class weight',ratio,flush=True)
        # Hyperparameter selection uses validation only. Smoke skips baseline and test evaluation.
        baseline=None;best_C=None;best_baseline_loss=float('inf')
        if not args.smoke:
            for c in settings['logistic_C_grid']:
                candidate=LogisticRegression(C=c,solver='liblinear',class_weight={0:1,1:ratio},max_iter=3000,random_state=seed)
                candidate.fit(flat[train],y[train])
                loss=balanced_logloss(y[val],candidate.predict_proba(flat[val])[:,1],ratio)
                if loss<best_baseline_loss:baseline=candidate;best_C=c;best_baseline_loss=loss
            import pickle
            with (folder/'logistic.pkl').open('wb') as stream:pickle.dump(baseline,stream)
            save(folder/'baseline_selection.json',dict(C=best_C,validation_weighted_logloss=best_baseline_loss))
        model=GeneGNN(x.shape[1],adj).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=0.001,weight_decay=0.0001)
        criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio,device=device))
        best=float('inf');best_state=None;history=[];stale=0;best_epoch=0
        for epoch in range(settings['epochs']):
            model.train();order=torch.tensor(np.random.permutation(train));loss_sum=0
            for block in order.split(32):
                optimizer.zero_grad(set_to_none=True)
                logits=model(x[block].to(device));truth=torch.from_numpy(y[block.numpy()]).to(device)
                loss=criterion(logits,truth);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                optimizer.step();loss_sum+=float(loss.detach())*len(block)
            vp=probabilities(model,x,val,device);vl=balanced_logloss(y[val],vp,ratio)
            history.append(dict(epoch=epoch+1,train_loss=loss_sum/len(train),validation_weighted_logloss=vl))
            if vl<best-0.00001:
                best=vl;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                torch.save(best_state,folder/'best.pt')
            else:stale+=1
            save(folder/'history.json',history)
            save(out/'progress.json',dict(drug=drug,epoch=epoch+1,best_epoch=best_epoch,validation_loss=vl,completed_drugs=len(all_metrics)//3))
            if epoch==0 or (epoch+1)%5==0:print(drug,'epoch',epoch+1,'validation loss',round(vl,5),'seconds',round(time.monotonic()-start),flush=True)
            if stale>=15:break
        model.load_state_dict(best_state)
        if args.smoke:
            reload_loss=balanced_logloss(y[val],probabilities(model,x,val,device),ratio)
            save(out/'SMOKE.json',dict(status='success',device=str(device),epochs=len(history),validation_loss=best,
                checkpoint_reload_validation_loss=reload_loss,test_evaluated=False))
            print('Smoke success; test set not evaluated',flush=True);return
        gp=probabilities(model,x,test,device);bp=baseline.predict_proba(flat[test])[:,1]
        prior=float(y[train].mean());mp=np.full(len(test),prior)
        scores=[]
        for name,probs in [('majority_prior',mp),('logistic',bp),('string_gnn',gp)]:
            scores.append(dict(antibiotic=drug,model=name,**metrics(y[test],probs)))
        pd.DataFrame(dict(isolate_id=[ids[i] for i in test],laboratory_label=y[test].astype(int),
            logistic_probability=bp,string_gnn_probability=gp)).to_csv(folder/'test_predictions.csv',index=False)
        save(folder/'metrics.json',scores)
        save(folder/'training_summary.json',dict(best_epoch=best_epoch,epochs=len(history),seconds=time.monotonic()-start,
            logistic_C=best_C,train_n=len(train),validation_n=len(val),test_n=len(test)))
        save(folder/'complete.json',dict(outputs={name:sha(folder/name) for name in
            ['metrics.json','test_predictions.csv','best.pt','logistic.pkl','split.json']}))
        all_metrics.extend(scores);pd.DataFrame(all_metrics).to_csv(out/'metrics.csv',index=False)
        print(drug,'completed',json.dumps(scores),flush=True)
        del model,optimizer,best_state
        if device.type=='cuda':torch.cuda.empty_cache()
    pd.DataFrame(all_metrics).to_csv(out/'metrics.csv',index=False)
    lines=['# Exploratory STRING R/S comparison','',settings['label_source']+'.',
        'One stratified 80/10/10 split per antibiotic. Laboratory-label exploratory holdout; not a reproduction of the historical ten-split benchmark.',
        'PR-AUC is average precision. Both models receive the same presence and observed/missing indicators. GNN uses a fixed external STRING topology.',
        'A difference between logistic regression and GNN does not isolate the benefit of edges; an architecture-matched no-edge ablation is still needed.','',
        '| Antibiotic | Model | AUROC | PR-AUC (AP) | Balanced accuracy | Resistant recall | Specificity | Resistant F1 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in all_metrics:lines.append('| '+r['antibiotic']+' | '+r['model']+' | '+' | '.join(f'{r[k]:.3f}' for k in
        ['auroc','pr_auc_ap','balanced_accuracy','resistant_recall','specificity','resistant_f1'])+' |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save(out/'complete.json',dict(drugs=6,models=['majority_prior','logistic','string_gnn'],
        metrics_sha256=sha(out/'metrics.csv'),report_sha256=sha(out/'REPORT.md')))
    print('All six exploratory comparisons complete',flush=True)

if __name__=='__main__':main()
