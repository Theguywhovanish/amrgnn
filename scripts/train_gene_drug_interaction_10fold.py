"""Ten-fold random test of explicit antibiotic--AMR gene interactions."""
import json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import metrics
from train_joint_smiles import load_smiles
from train_amr_smiles_gated_10fold import Model
from train_fully_combined_mutations import MATRIX

ROOT=Path(__file__).resolve().parents[1]; LABEL_DIR=ROOT/'experiments/patric_remaining_labels_2026-11-13'; SEL=ROOT/'experiments/laboratory_10fold_remaining_patric_10/selection'; OUT=ROOT/'experiments/gene_drug_interaction_10fold'; DRUGS=['Amikacin','Aztreonam','Cefazolin','Cefepime','Cefoxitin','Ceftazidime','Cefuroxime','Nitrofurantoin','Piperacillin','Trimethoprim']
PATTERNS={'Amikacin':['aac','aph','ant','armA','rmt'],'Aztreonam':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Cefazolin':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Cefepime':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Cefoxitin':['bla','amp','cmy','fox','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Ceftazidime':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Cefuroxime':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Nitrofurantoin':['nfs','oqx','emr'],'Piperacillin':['bla','amp','kpc','ndm','vim','imp','oxa','ctx','shv','tem'],'Trimethoprim':['dfr','sul']}

class InteractionModel(nn.Module):
    def __init__(self,n_unitigs,n_extra,vocab,tokens):
        super().__init__(); self.genomic=Genomic(n_unitigs,32); self.amr=nn.Sequential(nn.Linear(n_extra,32),nn.ReLU(),nn.Dropout(.2)); self.smiles=__import__('train_joint_smiles',fromlist=['SmilesEncoder']).SmilesEncoder(vocab,32); self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,32),nn.ReLU(),nn.Dropout(.25),nn.Linear(32,1)); self.register_buffer('tokens',torch.as_tensor(tokens,dtype=torch.long))
    def forward(self,x,graphs,extra,idx):
        z=torch.cat([self.genomic(x,graphs)[idx],self.amr(extra),self.smiles(self.tokens.unsqueeze(0).expand(len(idx),-1))],1); return self.head(z).flatten()

def fit(drug,fold,device,packed,lookup,encoded,vocab):
    folder=SEL/f'split_{fold:02d}'/drug; split=json.loads((folder/'split.json').read_text()); ids=sum((split[k] for k in ['train','validation','test']),[]); pos={s:i for i,s in enumerate(ids)}; label=pd.read_csv(LABEL_DIR/f'labels_{drug}_patric_laboratory.csv',dtype={'id':str}).set_index('id')[drug].astype(int); y=torch.tensor([label[s] for s in ids],dtype=torch.float32,device=device); parts=[torch.tensor([pos[s] for s in split[k]],device=device) for k in ['train','validation','test']]; rows=pd.read_csv(folder/'selected_unitigs.tsv',sep='\t').variant.to_numpy(dtype=np.int64); cols=np.array([lookup[s] for s in ids]); x=torch.tensor(((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy(),dtype=torch.float32,device=device); out=OUT/f'fold_{fold:02d}'/drug; out.mkdir(parents=True,exist_ok=True); extra,vocab_genes,_,_=prepare_annotations(ids,split,out); mask=np.array([any(p in str(g).lower() for p in PATTERNS[drug]) for g in vocab_genes],dtype=np.float32); extra=torch.cat([extra,extra*torch.tensor(mask).unsqueeze(0)],1).to(device); graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    tr,va,te=parts; n0=(y[tr]==0).sum(); n1=(y[tr]==1).sum(); w0=len(tr)/(2*n0); w1=len(tr)/(2*n1); model=InteractionModel(x.shape[1],extra.shape[1],vocab,encoded[drug]).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); best=float('inf'); state=None; stale=0
    for ep in range(1,101):
        model.train(); opt.zero_grad(set_to_none=True); lg=model(x,graphs,extra[tr],tr); raw=nn.functional.binary_cross_entropy_with_logits(lg,y[tr],reduction='none'); loss=(raw*torch.where(y[tr]==1,w1,w0)).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); model.eval()
        with torch.no_grad(): lv=model(x,graphs,extra[va],va); rv=nn.functional.binary_cross_entropy_with_logits(lv,y[va],reduction='none'); score=float((rv*torch.where(y[va]==1,w1,w0)).mean())
        if score<best: best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=15: break
    model.load_state_dict(state); model.eval();
    with torch.no_grad(): prob=torch.sigmoid(model(x,graphs,extra[te],te)).cpu().numpy()
    truth=y[te].cpu().numpy(); result=dict(antibiotic=drug,fold=fold,model='AMR-GNN+gene-drug interactions+SMILES',**metrics(truth,prob)); print('COMPLETE',fold,drug,result['auroc'],flush=True); return result

def main():
    OUT.mkdir(parents=True,exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');
    if device.type!='cuda': raise RuntimeError('GPU expected')
    encoded,vocab=load_smiles(DRUGS); meta=json.loads((MATRIX/'matrix.json').read_text()); lookup={s:i for i,s in enumerate(meta['isolates'])}; packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape'])); records=[]; start=time.monotonic()
    for fold in range(1,11):
        for drug in DRUGS: records.append(fit(drug,fold,device,packed,lookup,encoded,len(vocab)))
        pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
    frame=pd.DataFrame(records); cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; frame.groupby('antibiotic')[cols].agg(['mean','std']).to_csv(OUT/'summary.csv'); (OUT/'manifest.json').write_text(json.dumps(dict(status='complete',folds=10,antibiotics=DRUGS,patterns=PATTERNS,elapsed_seconds=time.monotonic()-start),indent=2)); print(frame.groupby('antibiotic')[cols].mean().round(3).to_string())

if __name__=='__main__': main()
