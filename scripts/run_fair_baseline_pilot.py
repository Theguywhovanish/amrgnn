import json, torch, pandas as pd, numpy as np
from pathlib import Path
import train_combined_antibiotic_comparison as t
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import load_inputs, metrics
from train_combined_rs_pilot import normalized_adjacency
from train_fully_combined_mutations import MATRIX
ROOT=Path(__file__).resolve().parents[1]
def main():
    drug='Ceftriaxone'; fold=1; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); out=ROOT/'experiments/fair_baseline_pilot'; out.mkdir(parents=True,exist_ok=True)
    all_ids,all_genes,adj=load_inputs(device); gl={s:i for i,s in enumerate(all_ids)}; labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str}); ids=labels.id.tolist(); lookup={s:i for i,s in enumerate(ids)}
    split=json.loads((ROOT/f'experiments/laboratory_10fold_baseline_combined/fold_{fold:02d}/splits/{drug}/split.json').read_text()); pos=[np.array([lookup[s] for s in split[k]]) for k in ['train','validation','test']]
    extra,_,_,_=prepare_annotations(ids,split,out); extra=extra.to(device); meta=json.loads((MATRIX/'matrix.json').read_text()); ml={s:i for i,s in enumerate(meta['isolates'])}; packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape'])); rows=pd.read_csv(ROOT/f'experiments/laboratory_10fold_three_models/selection/split_{fold:02d}/{drug}/selected_unitigs.tsv',sep='\t').variant.to_numpy(dtype=np.int64); cols=np.array([ml[s] for s in ids]); bits=((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy(); x=torch.tensor(bits,dtype=torch.float32,device=device); graphs=[]
    for n in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/n,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device))
    genes=all_genes[[gl[s] for s in ids]]; y=labels[drug].to_numpy(dtype=np.float32); rows=[]
    for name in ['genomic_gnn','combined_amr_virulence']:
        measured,probs=t.train_model(name,drug,out,x,graphs,genes,adj,extra,y,pos,device,False,out/f'{name}_progress.json'); score=dict(antibiotic=drug,fold=fold,model=name,**metrics(y[pos[2]],probs)); rows.append(score); print(score,flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
if __name__=='__main__': main()
