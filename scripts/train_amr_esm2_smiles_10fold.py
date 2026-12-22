"""10-fold random evaluation with a frozen ESM-2 AMR-protein branch."""
from __future__ import annotations
import json, random, time, os
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import metrics
from train_joint_smiles import LABELS, load_smiles, SmilesEncoder
from train_fully_combined_mutations import MATRIX

ROOT=Path(__file__).resolve().parents[1]
DRUGS=list(LABELS)
ABLATION='full'

class Model(nn.Module):
    def __init__(self,n_unitigs,n_extra,vocab,tokens,protein_dim):
        super().__init__()
        self.genomic=Genomic(n_unitigs,1 if ABLATION=='genomic_only' else 32)
        self.amr=nn.Sequential(nn.Linear(n_extra,32),nn.ReLU(),nn.Dropout(.2))
        self.protein=nn.Sequential(nn.LayerNorm(protein_dim),nn.Linear(protein_dim,32),nn.ReLU(),nn.Dropout(.2))
        self.smiles=SmilesEncoder(vocab,32)
        n_parts = 1 + (ABLATION not in ['without_amr','genomic_only']) + (ABLATION not in ['without_esm','genomic_only','amr_only']) + (ABLATION=='full')
        width=32*n_parts
        self.gate=nn.Sequential(nn.Linear(width, n_parts),nn.Sigmoid())
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48),nn.ReLU(),nn.Dropout(.25),nn.Linear(48,1))
        self.register_buffer('tokens',torch.as_tensor(tokens,dtype=torch.long))
    def forward(self,x,graphs,extra,protein,idx):
        if ABLATION=='genomic_only':
            return self.genomic(x,graphs)[idx].flatten()
        parts=[self.genomic(x,graphs)[idx]]
        if ABLATION not in ['without_amr','genomic_only']: parts.append(self.amr(extra))
        if ABLATION not in ['without_esm','genomic_only','amr_only']: parts.append(self.protein(protein[idx]))
        if ABLATION not in ['without_smiles','genomic_only','amr_only','without_esm','without_amr']: parts.append(self.smiles(self.tokens.unsqueeze(0).expand(len(idx),-1)))
        z=torch.cat(parts,1)
        return self.head(z*torch.repeat_interleave(self.gate(z),32,1)).flatten()

def fit(drug,fold,split,encoded,vocab,emb,emb_lookup,out,device,max_epochs=100,patience=15):
    ids=sum((split[k] for k in ['train','validation','test']),[]); lookup={s:i for i,s in enumerate(ids)}
    label=pd.read_csv(LABELS[drug],dtype={'id':str}).set_index('id')[drug].astype(int)
    y=torch.tensor([label[s] for s in ids],dtype=torch.float32,device=device)
    parts=[torch.tensor([lookup[s] for s in split[k]],device=device) for k in ['train','validation','test']]
    folder=out/f'fold_{fold:02d}'/drug; folder.mkdir(parents=True,exist_ok=True)
    extra,_,_,_=prepare_annotations(ids,split,folder); extra=extra.to(device)
    meta=json.loads((MATRIX/'matrix.json').read_text()); matrix_lookup={s:i for i,s in enumerate(meta['isolates'])}
    packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape']))
    selection=ROOT/f'experiments/laboratory_10fold_three_models/selection/split_{fold:02d}/{drug}/selected_unitigs.tsv'
    rows=pd.read_csv(selection,sep='\t').variant.to_numpy(dtype=np.int64); cols=np.array([matrix_lookup[s] for s in ids])
    bits=((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy()
    x=torch.tensor(bits,dtype=torch.float32,device=device)
    protein=torch.stack([emb[emb_lookup[s]] for s in ids]).to(device)
    graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    tr,va,te=parts; n0=(y[tr]==0).sum(); n1=(y[tr]==1).sum(); w0=len(tr)/(2*n0); w1=len(tr)/(2*n1)
    model=Model(x.shape[1],extra.shape[1],vocab,encoded[drug],protein.shape[1]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); best=float('inf'); state=None; stale=0
    for _ in range(max_epochs):
        model.train(); opt.zero_grad(set_to_none=True); lg=model(x,graphs,extra[tr],protein,tr)
        raw=nn.functional.binary_cross_entropy_with_logits(lg,y[tr],reduction='none'); loss=(raw*torch.where(y[tr]==1,w1,w0)).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); model.eval()
        with torch.no_grad(): lv=model(x,graphs,extra[va],protein,va); rv=nn.functional.binary_cross_entropy_with_logits(lv,y[va],reduction='none'); score=float((rv*torch.where(y[va]==1,w1,w0)).mean())
        if score<best: best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=patience: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): prob=torch.sigmoid(model(x,graphs,extra[te],protein,te)).cpu().numpy()
    truth=y[te].cpu().numpy(); rec=dict(antibiotic=drug,fold=fold,model='AMR-GNN+AMRFinder+ESM2+SMILES',**metrics(truth,prob)); (folder/'metrics.json').write_text(json.dumps(rec,indent=2)); print('COMPLETE',fold,drug,rec['auroc'],flush=True); return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--folds',type=int,default=10); ap.add_argument('--max-epochs',type=int,default=100); ap.add_argument('--patience',type=int,default=15); ap.add_argument('--ablation',choices=['full','without_smiles','without_amr','without_esm','genomic_only','amr_only'],default='full'); args=ap.parse_args()
    global ABLATION; ABLATION=args.ablation
    tag=os.environ.get('ESM2_RUN_TAG',''); out=ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_original_{args.folds}fold{tag}'; out.mkdir(parents=True,exist_ok=True)
    encoded,vocab=load_smiles(DRUGS); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    emb=torch.load(Path(os.environ.get('ESM2_EMBEDDING_PATH',ROOT/'experiments/esm2_amr_embeddings/embeddings.pt')),weights_only=True); order=json.loads((ROOT/'experiments/esm2_amr_embeddings/isolate_order.json').read_text()); emb_lookup={s:i for i,s in enumerate(order)}
    random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222); records=[]; started=time.monotonic()
    for fold in range(1,args.folds+1):
        for drug in DRUGS:
            split=json.loads((ROOT/f'experiments/laboratory_10fold_three_models/selection/split_{fold:02d}/{drug}/split.json').read_text()); records.append(fit(drug,fold,split,encoded,len(vocab),emb,emb_lookup,out,device,args.max_epochs,args.patience))
        pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    frame=pd.DataFrame(records); cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; frame.groupby('antibiotic')[cols].agg(['mean','std']).to_csv(out/'summary.csv'); (out/'manifest.json').write_text(json.dumps({'status':'complete','folds':10,'antibiotics':DRUGS,'elapsed_seconds':time.monotonic()-started},indent=2)); print(frame.groupby('antibiotic')[cols].mean().round(3).to_string())
if __name__=='__main__': main()
