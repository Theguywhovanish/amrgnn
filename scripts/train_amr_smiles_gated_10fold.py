"""Ten random-fold evaluation of AMR-GNN + AMRFinder + SMILES gated fusion."""
from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import metrics, sha
from train_joint_smiles import LABELS, load_smiles, SmilesEncoder

ROOT=Path(__file__).resolve().parents[1]
DRUGS=list(LABELS)

class Model(nn.Module):
    def __init__(self,n_unitigs,n_extra,vocab,tokens):
        super().__init__(); self.genomic=Genomic(n_unitigs,32); self.amr=nn.Sequential(nn.Linear(n_extra,32),nn.ReLU(),nn.Dropout(.2)); self.smiles=SmilesEncoder(vocab,32); self.gate=nn.Sequential(nn.Linear(96,3),nn.Sigmoid()); self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32),nn.ReLU(),nn.Dropout(.25),nn.Linear(32,1)); self.register_buffer('tokens',torch.as_tensor(tokens,dtype=torch.long))
    def forward(self,x,graphs,extra,idx):
        z=torch.cat([self.genomic(x,graphs)[idx],self.amr(extra),self.smiles(self.tokens.unsqueeze(0).expand(len(idx),-1))],1); return self.head(z*torch.repeat_interleave(self.gate(z),32,1)).flatten()

def fit(drug,fold,split,encoded,vocab,out,device,smoke=False):
    ids=sum((split[k] for k in ['train','validation','test']),[]); lookup={s:i for i,s in enumerate(ids)}; label=pd.read_csv(LABELS[drug],dtype={'id':str}).set_index('id')[drug].astype(int); y=torch.tensor([label[s] for s in ids],dtype=torch.float32,device=device); parts=[torch.tensor([lookup[s] for s in split[k]],device=device) for k in ['train','validation','test']]
    folder=out/f'fold_{fold:02d}'/drug; folder.mkdir(parents=True,exist_ok=True); extra,_,_,_=prepare_annotations(ids,split,folder); extra=extra.to(device); fd=ROOT/('data/node_features' if drug=='Ceftriaxone' else f'data/node_features_{drug}'); x=torch.stack([torch.load(fd/(s+'.pt'),weights_only=True).float().flatten() for s in ids]).to(device); graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    tr,va,te=parts; n0=(y[tr]==0).sum(); n1=(y[tr]==1).sum(); w0=len(tr)/(2*n0); w1=len(tr)/(2*n1); model=Model(x.shape[1],extra.shape[1],vocab,encoded[drug]).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); best=float('inf'); state=None; stale=0; max_epochs=2 if smoke else 100
    for ep in range(1,max_epochs+1):
        model.train(); opt.zero_grad(set_to_none=True); lg=model(x,graphs,extra[tr],tr); raw=nn.functional.binary_cross_entropy_with_logits(lg,y[tr],reduction='none'); loss=(raw*torch.where(y[tr]==1,w1,w0)).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); model.eval()
        with torch.no_grad(): lv=model(x,graphs,extra[va],va); rv=nn.functional.binary_cross_entropy_with_logits(lv,y[va],reduction='none'); score=float((rv*torch.where(y[va]==1,w1,w0)).mean())
        if score<best: best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=15 and not smoke: break
    model.load_state_dict(state); model.eval();
    with torch.no_grad(): prob=torch.sigmoid(model(x,graphs,extra[te],te)).cpu().numpy()
    truth=y[te].cpu().numpy(); score=dict(antibiotic=drug,fold=fold,model='AMR-GNN+AMRFinder+SMILES_gated',**metrics(truth,prob)); pd.DataFrame(dict(isolate_id=split['test'],label=truth.astype(int),probability=prob)).to_csv(folder/'test_predictions.csv',index=False); (folder/'metrics.json').write_text(json.dumps(score,indent=2)); print('COMPLETE',fold,drug,score['auroc'],flush=True); return score

def main():
    out=ROOT/'experiments/amr_smiles_gated_10fold'; out.mkdir(parents=True,exist_ok=True); encoded,vocab=load_smiles(DRUGS); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');
    if device.type!='cuda': raise RuntimeError('GPU expected')
    random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222); records=[]; started=time.monotonic(); smoke=False
    for fold in range(1,11):
        for drug in DRUGS:
            split=json.loads((ROOT/f'experiments/laboratory_10fold_three_models/selection/split_{fold:02d}/{drug}/split.json').read_text()); records.append(fit(drug,fold,split,encoded,len(vocab),out,device,smoke))
        pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    frame=pd.DataFrame(records); cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; summary=frame.groupby('antibiotic')[cols].agg(['mean','std']); summary.to_csv(out/'summary.csv'); manifest=dict(status='complete',folds=10,antibiotics=DRUGS,elapsed_seconds=time.monotonic()-started); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(summary.round(3).to_string())

if __name__=='__main__': main()
