"""Per-antibiotic AMR-GNN + AMRFinder + SMILES gated fusion pilot."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import metrics, sha
from train_joint_smiles import LABELS, load_smiles, make_split, SmilesEncoder

ROOT=Path(__file__).resolve().parents[1]

class AMRSmilesModel(nn.Module):
    def __init__(self, n_unitigs, n_amr, vocab):
        super().__init__(); self.genomic=Genomic(n_unitigs,32); self.amr=nn.Sequential(nn.Linear(n_amr,32),nn.ReLU(),nn.Dropout(.2)); self.smiles=SmilesEncoder(vocab,32)
        self.gate=nn.Sequential(nn.Linear(96,3),nn.Sigmoid()); self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32),nn.ReLU(),nn.Dropout(.25),nn.Linear(32,1))
    def forward(self,x,graphs,extra,idx,tokens):
        a=self.genomic(x,graphs)[idx]; b=self.amr(extra); c=self.smiles(tokens); z=torch.cat([a,b,c],1); g=self.gate(z); return self.head(z*torch.repeat_interleave(g,32,dim=1)).flatten()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='experiments/amr_smiles_gated'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args(); out=ROOT/args.output; out.mkdir(parents=True,exist_ok=True)
    drugs=list(LABELS); smiles,vocab=load_smiles(drugs); labels={d:pd.read_csv(p,dtype={'id':str}).set_index('id')[d].dropna().astype(int).to_dict() for d,p in LABELS.items()}; ids=sorted(set.intersection(*(set(x) for x in labels.values()))); tr,va,te=make_split(ids,labels,222); tr_list,va_list,te_list=sorted(tr),sorted(va),sorted(te); all_ids=sorted(tr|va|te); pos={s:i for i,s in enumerate(all_ids)}; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');
    if device.type!='cuda': raise RuntimeError('GPU expected')
    random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222); torch.set_num_threads(4); records=[]; started=time.monotonic()
    for d in drugs:
        folder=out/d; folder.mkdir(parents=True,exist_ok=True); split={'train':list(tr),'validation':list(va),'test':list(te)}; extra, vocab_genes, _, qc=prepare_annotations(all_ids,split,folder); extra=extra.to(device); fd=ROOT/('data/node_features' if d=='Ceftriaxone' else f'data/node_features_{d}'); x=torch.stack([torch.load(fd/(i+'.pt'),weights_only=True).float().flatten() for i in all_ids]).to(device); graphs=[]
        for name in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
            f=pd.read_csv(ROOT/'data/edge_matrices'/name,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[all_ids,all_ids].to_numpy()).to(device))
        y=torch.tensor([labels[d][i] for i in all_ids],dtype=torch.float32,device=device); train=torch.tensor([pos[i] for i in tr_list],device=device); val=torch.tensor([pos[i] for i in va_list],device=device); test=torch.tensor([pos[i] for i in te_list],device=device); n0=(y[train]==0).sum(); n1=(y[train]==1).sum(); w0=len(train)/(2*n0); w1=len(train)/(2*n1); tok=torch.tensor(smiles[d],dtype=torch.long,device=device).unsqueeze(0)
        model=AMRSmilesModel(x.shape[1],extra.shape[1],len(vocab)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); best=float('inf'); best_state=None; stale=0; max_epochs=2 if args.smoke else args.epochs
        for epoch in range(1,max_epochs+1):
            model.train(); opt.zero_grad(set_to_none=True); lg=model(x,graphs,extra[train],train,tok.expand(len(train),-1)); raw=nn.functional.binary_cross_entropy_with_logits(lg,y[train],reduction='none'); loss=(raw*torch.where(y[train]==1,w1,w0)).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); model.eval()
            with torch.no_grad():
                lv=model(x,graphs,extra[val],val,tok.expand(len(val),-1)); rawv=nn.functional.binary_cross_entropy_with_logits(lv,y[val],reduction='none'); score=float((rawv*torch.where(y[val]==1,w1,w0)).mean())
            if score<best: best=score; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
            if epoch==1 or epoch%10==0: print(d,'epoch',epoch,'val',round(score,4),flush=True)
            if not args.smoke and stale>=15: break
        model.load_state_dict(best_state); model.eval();
        with torch.no_grad(): prob=torch.sigmoid(model(x,graphs,extra[test],test,tok.expand(len(test),-1))).cpu().numpy()
        truth=y[test].cpu().numpy(); score=dict(antibiotic=d,model='AMR-GNN+AMRFinder+SMILES_gated',**metrics(truth,prob)); records.append(score); pd.DataFrame(dict(isolate_id=te_list, label=truth.astype(int), probability=prob)).to_csv(folder/'test_predictions.csv',index=False); (folder/'metrics.json').write_text(json.dumps(score,indent=2)); print('SCORED',d,score['auroc'],flush=True)
        del model,x,graphs,extra; torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False); manifest=dict(status='smoke_complete' if args.smoke else 'complete',model='per-antibiotic genomic GNN + AMRFinder features + SMILES character encoder + gated fusion',antibiotics=drugs,isolates=len(all_ids),epochs=max_epochs,elapsed_seconds=time.monotonic()-started,label_sha256={d:sha(p) for d,p in LABELS.items()}); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
