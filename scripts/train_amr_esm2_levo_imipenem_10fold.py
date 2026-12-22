"""ESM-2 evaluation for Levofloxacin and Imipenem using selected unitigs."""
from pathlib import Path
import argparse,json,time,os
import numpy as np,pandas as pd,torch
from train_combined_amr_pilot import prepare_annotations
from train_combined_rs_pilot import normalized_adjacency
from train_string_rs_exploratory import metrics
from train_joint_smiles import load_smiles
from train_amr_esm2_smiles_10fold import Model
from train_fully_combined_mutations import MATRIX
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'experiments/amr_esm2_levo_imipenem_10fold'; DRUGS=['Levofloxacin','Imipenem']
def fit(d,fold,device,packed,lookup,enc,vocab,emb,elook,pat):
    folder=ROOT/f'experiments/laboratory_10fold_three_models/selection/split_{fold:02d}/{d}'; split=json.loads((folder/'split.json').read_text()); ids=sum((split[k] for k in ['train','validation','test']),[]); pos={s:i for i,s in enumerate(ids)}; y0=pd.read_csv(ROOT/f'data/labels_{d}.csv',dtype={'id':str}).set_index('id')[d].astype(int); y=torch.tensor([y0[s] for s in ids],dtype=torch.float32,device=device); parts=[torch.tensor([pos[s] for s in split[k]],device=device) for k in ['train','validation','test']]; rows=pd.read_csv(folder/'selected_unitigs.tsv',sep='\t').variant.to_numpy(dtype=np.int64); cols=np.array([lookup[s] for s in ids]); x=torch.tensor(((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy(),dtype=torch.float32,device=device); o=OUT/f'fold_{fold:02d}'/d; o.mkdir(parents=True,exist_ok=True); extra,_,_,_=prepare_annotations(ids,split,o); extra=extra.to(device); protein=torch.stack([emb[elook[s]] for s in ids]).to(device); graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    tr,va,te=parts; n0=(y[tr]==0).sum(); n1=(y[tr]==1).sum(); w0=len(tr)/(2*n0); w1=len(tr)/(2*n1); m=Model(x.shape[1],extra.shape[1],vocab,enc[d],protein.shape[1]).to(device); opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-4); best=1e9; state=None; stale=0
    for _ in range(100):
        m.train(); opt.zero_grad(set_to_none=True); l=m(x,graphs,extra[tr],protein,tr); raw=torch.nn.functional.binary_cross_entropy_with_logits(l,y[tr],reduction='none'); (raw*torch.where(y[tr]==1,w1,w0)).mean().backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5); opt.step(); m.eval()
        with torch.no_grad(): v=m(x,graphs,extra[va],protein,va); rv=torch.nn.functional.binary_cross_entropy_with_logits(v,y[va],reduction='none'); score=float((rv*torch.where(y[va]==1,w1,w0)).mean())
        if score<best: best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        else: stale+=1
        if stale>=15: break
    m.load_state_dict(state); m.eval();
    with torch.no_grad(): p=torch.sigmoid(m(x,graphs,extra[te],protein,te)).cpu().numpy()
    rec=dict(antibiotic=d,fold=fold,model='AMR-GNN+AMRFinder+ESM2+SMILES',**metrics(y[te].cpu().numpy(),p)); print('COMPLETE',fold,d,rec['auroc'],flush=True); return rec
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--folds',type=int,default=10); ap.add_argument('--max-epochs',type=int,default=100); ap.add_argument('--patience',type=int,default=15); ap.add_argument('--ablation',default='full'); a=ap.parse_args(); import train_amr_esm2_smiles_10fold as esm_model; esm_model.ABLATION=a.ablation; global OUT; tag=os.environ.get('ESM2_RUN_TAG',''); OUT=ROOT/f'experiments/amr_esm2_ablation_{a.ablation}_levo_imipenem_{a.folds}fold{tag}'; OUT.mkdir(parents=True,exist_ok=True); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); enc,vocab=load_smiles(DRUGS); meta=json.loads((MATRIX/'matrix.json').read_text()); lookup={s:i for i,s in enumerate(meta['isolates'])}; packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape'])); emb=torch.load(Path(os.environ.get('ESM2_EMBEDDING_PATH',ROOT/'experiments/esm2_amr_embeddings/embeddings.pt')),weights_only=True); order=json.loads((ROOT/'experiments/esm2_amr_embeddings/isolate_order.json').read_text()); elook={s:i for i,s in enumerate(order)}; rec=[]; st=time.monotonic()
    for fold in range(1,a.folds+1):
        for d in DRUGS: rec.append(fit(d,fold,device,packed,lookup,enc,len(vocab),emb,elook,a.patience))
        pd.DataFrame(rec).to_csv(OUT/'metrics.csv',index=False)
    f=pd.DataFrame(rec); c=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; f.groupby('antibiotic')[c].agg(['mean','std']).to_csv(OUT/'summary.csv'); (OUT/'manifest.json').write_text(json.dumps({'status':'complete','folds':a.folds,'antibiotics':DRUGS,'completed_models':len(rec),'elapsed_seconds':time.monotonic()-st},indent=2))
if __name__=='__main__': main()
