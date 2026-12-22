"""ESM-2 protein branch for the ten PATRIC-labeled antibiotics."""
from __future__ import annotations
import json, time, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from train_combined_rs_pilot import normalized_adjacency
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import metrics
from train_joint_smiles import load_smiles
import train_amr_esm2_smiles_10fold as esm_model
Model=esm_model.Model
from train_fully_combined_mutations import MATRIX

ROOT=Path(__file__).resolve().parents[1]; LABEL_DIR=ROOT/'experiments/patric_remaining_labels_2026-11-13'; SEL=ROOT/'experiments/laboratory_10fold_remaining_patric_10/selection'; OUT=ROOT/'experiments/amr_esm2_remaining_10fold'
DRUGS=['Amikacin','Aztreonam','Cefazolin','Cefepime','Cefoxitin','Ceftazidime','Cefuroxime','Nitrofurantoin','Piperacillin','Trimethoprim']

def fit(drug,fold,device,packed,lookup,encoded,vocab,emb,emb_lookup,max_epochs,patience):
    folder=SEL/f'split_{fold:02d}'/drug; split=json.loads((folder/'split.json').read_text()); ids=sum((split[k] for k in ['train','validation','test']),[]); pos={s:i for i,s in enumerate(ids)}; labels=pd.read_csv(LABEL_DIR/f'labels_{drug}_patric_laboratory.csv',dtype={'id':str}).set_index('id')[drug].astype(int); y=torch.tensor([labels[s] for s in ids],dtype=torch.float32,device=device); parts=[torch.tensor([pos[s] for s in split[k]],device=device) for k in ['train','validation','test']]
    rows=pd.read_csv(folder/'selected_unitigs.tsv',sep='\t').variant.to_numpy(dtype=np.int64); cols=np.array([lookup[s] for s in ids]); bits=((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy(); x=torch.tensor(bits,dtype=torch.float32,device=device); feature_out=OUT/f'fold_{fold:02d}'/drug; feature_out.mkdir(parents=True,exist_ok=True); extra,_,_,_=prepare_annotations(ids,split,feature_out); extra=extra.to(device); protein=torch.stack([emb[emb_lookup[s]] for s in ids]).to(device); graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    tr,va,te=parts; n0=(y[tr]==0).sum(); n1=(y[tr]==1).sum(); w0=len(tr)/(2*n0); w1=len(tr)/(2*n1); model=Model(x.shape[1],extra.shape[1],vocab,encoded[drug],protein.shape[1]).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); best=float('inf'); state=None; stale=0
    for _ in range(max_epochs):
        model.train(); opt.zero_grad(set_to_none=True); lg=model(x,graphs,extra[tr],protein,tr); raw=torch.nn.functional.binary_cross_entropy_with_logits(lg,y[tr],reduction='none'); loss=(raw*torch.where(y[tr]==1,w1,w0)).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); model.eval()
        with torch.no_grad(): lv=model(x,graphs,extra[va],protein,va); rv=torch.nn.functional.binary_cross_entropy_with_logits(lv,y[va],reduction='none'); score=float((rv*torch.where(y[va]==1,w1,w0)).mean())
        if score<best: best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=patience: break
    model.load_state_dict(state); model.eval();
    with torch.no_grad(): prob=torch.sigmoid(model(x,graphs,extra[te],protein,te)).cpu().numpy()
    truth=y[te].cpu().numpy(); rec=dict(antibiotic=drug,fold=fold,model='AMR-GNN+AMRFinder+ESM2+SMILES',**metrics(truth,prob)); print('COMPLETE',fold,drug,rec['auroc'],flush=True); return rec

def main():
    import argparse
    global OUT
    ap=argparse.ArgumentParser(); ap.add_argument('--folds',type=int,default=10); ap.add_argument('--max-epochs',type=int,default=100); ap.add_argument('--patience',type=int,default=15); ap.add_argument('--ablation',default='full'); args=ap.parse_args(); esm_model.ABLATION=args.ablation; tag=os.environ.get('ESM2_RUN_TAG',''); OUT=ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_remaining_{args.folds}fold{tag}'; OUT.mkdir(parents=True,exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); encoded,vocab=load_smiles(DRUGS); meta=json.loads((MATRIX/'matrix.json').read_text()); lookup={s:i for i,s in enumerate(meta['isolates'])}; packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape'])); emb=torch.load(Path(os.environ.get('ESM2_EMBEDDING_PATH',ROOT/'experiments/esm2_amr_embeddings/embeddings.pt')),weights_only=True); order=json.loads((ROOT/'experiments/esm2_amr_embeddings/isolate_order.json').read_text()); emb_lookup={s:i for i,s in enumerate(order)}; records=[]; start=time.monotonic()
    for fold in range(1,args.folds+1):
        for drug in DRUGS: records.append(fit(drug,fold,device,packed,lookup,encoded,len(vocab),emb,emb_lookup,args.max_epochs,args.patience))
        pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
    frame=pd.DataFrame(records); cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; frame.groupby('antibiotic')[cols].agg(['mean','std']).to_csv(OUT/'summary.csv'); (OUT/'manifest.json').write_text(json.dumps({'status':'complete','folds':args.folds,'antibiotics':DRUGS,'completed_models':len(records),'elapsed_seconds':time.monotonic()-start},indent=2)); print(frame.groupby('antibiotic')[cols].mean().round(3).to_string())
if __name__=='__main__': main()
