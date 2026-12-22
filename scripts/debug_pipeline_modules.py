"""Module-by-module reproduction test for one verified laboratory fold."""
import json, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from train_combined_rs_pilot import normalized_adjacency, Genomic
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import load_inputs, metrics
import laboratory_cv_fold_01_generated as verified
import train_combined_antibiotic_comparison as shared
ROOT=Path(__file__).resolve().parents[1]
def main():
    drug='Ceftriaxone'; fold=1; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    label_path=ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_Ceftriaxone_bvbrc_laboratory.csv'; labels=pd.read_csv(label_path,dtype={'id':str}); ids=labels.id.tolist(); lookup={s:i for i,s in enumerate(ids)}
    split=json.loads((ROOT/'experiments/laboratory_10fold_baseline_combined/fold_01/splits/Ceftriaxone/split.json').read_text()); pos=[np.array([lookup[s] for s in split[k]]) for k in ['train','validation','test']]; y=labels[drug].to_numpy(dtype=np.float32)
    print('LABELS',len(ids),{k:dict(zip(*np.unique(y[p],return_counts=True))) for k,p in zip(['train','validation','test'],pos)})
    fd=ROOT/'data/node_features'; x=torch.stack([torch.load(fd/(s+'.pt'),weights_only=True).float().flatten() for s in ids]).to(device); print('FEATURES',tuple(x.shape),'std',float(x.std()),'finite',bool(torch.isfinite(x).all()))
    graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device)); print('GRAPH',n,tuple(graphs[-1].shape),graphs[-1]._nnz())
    model=Genomic(x.shape[1]).to(device); z=model(x,graphs).flatten(); print('FORWARD',tuple(z.shape),'finite',bool(torch.isfinite(z).all()))
    loss=torch.nn.functional.binary_cross_entropy_with_logits(z[torch.as_tensor(pos[0],device=device)],torch.tensor(y[pos[0]],device=device)); loss.backward(); print('GRAD',float(loss),sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None))
    out=ROOT/'experiments/module_debug'; out.mkdir(parents=True,exist_ok=True); extra,_,_,_=prepare_annotations(ids,split,out); extra=extra.to(device); all_ids,all_genes,adj=load_inputs(device); gl={s:i for i,s in enumerate(all_ids)}; genes=all_genes[[gl[s] for s in ids]]
    random.seed(423); np.random.seed(423); torch.manual_seed(423); torch.cuda.manual_seed_all(423)
    m,p=verified.train_model('genomic_gnn',drug,out,x,graphs,genes,adj,extra,y,pos,device,False,out/'verified_progress.json'); print('VERIFIED_TRAINER',m); print('VERIFIED_METRICS',metrics(y[pos[2]],p))
    random.seed(423); np.random.seed(423); torch.manual_seed(423); torch.cuda.manual_seed_all(423)
    m2,p2=shared.train_model('genomic_gnn',drug,out,x,graphs,genes,adj,extra,y,pos,device,False,out/'shared_progress.json'); print('SHARED_TRAINER',m2); print('SHARED_METRICS',metrics(y[pos[2]],p2))
if __name__=='__main__': main()
