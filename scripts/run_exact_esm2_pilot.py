import json, torch, pandas as pd, numpy as np
from pathlib import Path
import train_combined_antibiotic_comparison as t
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import load_inputs, metrics
from train_combined_rs_pilot import normalized_adjacency
from train_joint_smiles import load_smiles
ROOT=Path(__file__).resolve().parents[1]
def main():
    drug='Ceftriaxone'; out=ROOT/'experiments/exact_esm2_pilot'; out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ids,genes,adj=load_inputs(device); gl={s:i for i,s in enumerate(ids)}
    labels=pd.read_csv(ROOT/'data/labels.csv',dtype={'id':str}); ids=labels.id.tolist(); split=json.loads((ROOT/'experiments/string_rs_exploratory/Ceftriaxone/split.json').read_text()); lookup={s:i for i,s in enumerate(ids)}; pos=[np.array([lookup[s] for s in split[k]]) for k in ['train','validation','test']]
    extra,_,_,_=prepare_annotations(ids,split,out); extra=extra.to(device)
    fd=ROOT/'data/node_features'; x=torch.stack([torch.load(fd/(s+'.pt'),weights_only=True).float().flatten() for s in ids]).to(device)
    graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    emb=torch.load(ROOT/'experiments/esm2_amr_embeddings/embeddings.pt',weights_only=True); order=json.loads((ROOT/'experiments/esm2_amr_embeddings/isolate_order.json').read_text()); el={s:i for i,s in enumerate(order)}; protein=torch.stack([emb[el[s]] for s in ids]).to(device)
    y=labels[drug].to_numpy(dtype=np.float32); genes=genes[[gl[s] for s in ids]]
    encoded,vocab=load_smiles([drug]); t.ESM_SMILES_TOKENS=(len(vocab),encoded[drug]); measured, probs=t.train_model('combined_amr_esm2_smiles',drug,out,x,graphs,genes,adj,extra,y,pos,device,False,out/'progress.json',protein=protein)
    score=dict(antibiotic=drug,model='combined_amr_esm2_smiles',**metrics(y[pos[2]],probs)); pd.DataFrame([score]).to_csv(out/'metrics_smiles.csv',index=False); (out/'training_summary_smiles.json').write_text(json.dumps(measured,indent=2))
    print('EXACT ESM2 PILOT COMPLETE')
if __name__=='__main__': main()
