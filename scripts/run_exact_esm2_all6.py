import json, torch, pandas as pd, numpy as np
from pathlib import Path
import train_combined_antibiotic_comparison as t
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import load_inputs, metrics
from train_combined_rs_pilot import normalized_adjacency
from train_joint_smiles import LABELS, load_smiles
ROOT=Path(__file__).resolve().parents[1]
DRUGS=list(LABELS)
def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); all_ids,all_genes,adj=load_inputs(device); gl={s:i for i,s in enumerate(all_ids)}; outroot=ROOT/'experiments/exact_esm2_all6'; outroot.mkdir(parents=True,exist_ok=True)
    emb=torch.load(ROOT/'experiments/esm2_amr_embeddings/embeddings.pt',weights_only=True); order=json.loads((ROOT/'experiments/esm2_amr_embeddings/isolate_order.json').read_text()); el={s:i for i,s in enumerate(order)}
    records=[]
    for drug in DRUGS:
        out=outroot/drug; out.mkdir(parents=True,exist_ok=True); labels=pd.read_csv(LABELS[drug],dtype={'id':str}); ids=labels.id.tolist(); split=json.loads((ROOT/'experiments/string_rs_exploratory'/drug/'split.json').read_text()); lookup={s:i for i,s in enumerate(ids)}; pos=[np.array([lookup[s] for s in split[k]]) for k in ['train','validation','test']]; extra,_,_,_=prepare_annotations(ids,split,out); extra=extra.to(device); fd=ROOT/('data/node_features' if drug=='Ceftriaxone' else f'data/node_features_{drug}'); x=torch.stack([torch.load(fd/(s+'.pt'),weights_only=True).float().flatten() for s in ids]).to(device); graphs=[]
        for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
            f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
        protein=torch.stack([emb[el[s]] for s in ids]).to(device); y=labels[drug].to_numpy(dtype=np.float32); genes=all_genes[[gl[s] for s in ids]]; encoded,vocab=load_smiles([drug]); t.ESM_SMILES_TOKENS=(len(vocab),encoded[drug])
        for name in ['combined_amr_esm2','combined_amr_esm2_smiles']:
            measured,probs=t.train_model(name,drug,out,x,graphs,genes,adj,extra,y,pos,device,False,out/f'{name}_progress.json',protein=protein); score=dict(antibiotic=drug,model=name,**metrics(y[pos[2]],probs)); records.append(score); print(score,flush=True)
        pd.DataFrame(records).to_csv(outroot/'metrics.csv',index=False)
    print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__': main()
