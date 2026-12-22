"""Original dual-GCN/LMF architecture with split-specific Pyseer unitigs."""
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_combined_antibiotic_comparison import train_model
from train_combined_amr_pilot import prepare_annotations
from train_string_rs_exploratory import load_inputs
from train_combined_rs_pilot import Genomic,normalized_adjacency
from train_string_rs_exploratory import ROOT,DRUGS,save,sha,metrics

SELECT=ROOT/'experiments/paper_elastic_net_selection'
MATRIX=ROOT/'experiments/paper_unitig_rebuild/merged'
OUT=ROOT/'experiments/paper_selected_combined'

def main():
    OUT.mkdir(exist_ok=True);started=time.monotonic();torch.set_num_threads(4)
    device=torch.device('cuda');assert torch.cuda.is_available()
    assert json.loads((SELECT/'complete.json').read_text())['fits']==60
    meta=json.loads((MATRIX/'matrix.json').read_text());lookup={s:i for i,s in enumerate(meta['isolates'])}
    packed=np.memmap(MATRIX/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape']))
    graph_frames=[]
    for name in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
        f=pd.read_csv(ROOT/'data/edge_matrices'/name,index_col=0,dtype=str);f.index=f.index.astype(str);graph_frames.append(f.astype(np.float32))
    save(OUT/'manifest.json',dict(architecture='Dual GCN128+rank4 LMF embedding32, STRING GNN embedding32, train-vocabulary AMR/virulence embedding32, fused classifier',
        optimizer='Established combined protocol: Adam .001 weight_decay .0001; clip5; batch32; max100 epochs; patience15; best validation weighted logloss; seed222',
        labels='BV-BRC laboratory R/S; I excluded',splits='10 saved random stratified holdouts, seeds522-531',
        features='Nonzero Pyseer representative unitigs per training split, not fixed862',
        limitations=['Transductive isolate graphs','Training-pattern deduplication uses representative unitigs; equivalent training patterns may differ on held-out samples','Existing SNP/FCGR graphs reused'],
        script_sha256=sha(__file__),selection_receipt_sha256=sha(SELECT/'complete.json')))
    all_ids,all_genes,adjacency=load_inputs(device)
    gene_lookup={s:i for i,s in enumerate(all_ids)}
    scores=[]
    for number in range(1,11):
        for drug in DRUGS:
            source=SELECT/f'split_{number:02d}'/drug;folder=OUT/f'split_{number:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'metrics.json').exists():scores.append(json.loads((folder/'metrics.json').read_text()));continue
            split=json.loads((source/'split.json').read_text());labels=pd.read_csv(ROOT/f'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels/labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str})
            ids=labels.id.tolist();position={s:i for i,s in enumerate(ids)}
            parts=[np.array([position[s] for s in split[k]]) for k in ['train','validation','test']]
            selected=pd.read_csv(source/'selected_unitigs.tsv',sep='\t');rows=selected.variant.to_numpy(dtype=np.int64)
            representatives=np.load(source/'representative_rows.npy');assert set(rows)<=set(representatives)
            assert len(set(rows))==len(rows)>0
            cols=np.array([lookup[s] for s in ids])
            values=((packed[rows[:,None],cols[None,:]//8]>>(cols[None,:]%8))&1).T.copy().astype(np.float32)
            assert np.all(values[parts[0]].std(axis=0)>0)
            x=torch.tensor(values,device=device);y=torch.tensor(labels[drug].to_numpy(dtype=np.float32),device=device)
            graphs=[normalized_adjacency(f.loc[ids,ids].to_numpy()).to(device) for f in graph_frames]
            genes=all_genes[[gene_lookup[s] for s in ids]]
            extra,vocabulary,annotation_hashes,qc=prepare_annotations(ids,split,folder)
            measured,p=train_model('combined_amr_virulence',drug,folder,x,graphs,genes,adjacency,extra,
                y.cpu().numpy(),parts,device,False,OUT/'current_training.json')
            best_epoch=measured['best_epoch']
            history=json.loads((folder/'combined_amr_virulence_history.json').read_text())
            save(folder/'training_summary.json',measured)
            truth=y[parts[2]].cpu().numpy();score=dict(antibiotic=drug,split=number,model='combined_pyseer_unitigs',selected_unitigs=len(rows),**metrics(truth,p))
            pd.DataFrame(dict(isolate_id=split['test'],laboratory_label=truth.astype(int),probability=p)).to_csv(folder/'test_predictions.csv',index=False)
            save(folder/'split.json',split);save(folder/'history.json',history);save(folder/'metrics.json',score)
            save(folder/'feature_manifest.json',dict(graph_row_indices=rows.tolist(),selected_sha256=sha(source/'selected_unitigs.tsv'),best_epoch=best_epoch))
            scores.append(score);pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
            save(OUT/'progress.json',dict(status='running',completed=len(scores),total=60,split=number,antibiotic=drug,seconds=time.monotonic()-started))
            print('COMPLETE',len(scores),drug,'split',number,'features',len(rows),'AUROC',round(score['auroc'],4),flush=True)
            del x,y,graphs,genes,extra;torch.cuda.empty_cache()
    summary=pd.DataFrame(scores).groupby('antibiotic')[['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']].agg(['mean','std'])
    summary.to_csv(OUT/'summary.csv');(OUT/'REPORT.md').write_text('# Combined pipeline with Pyseer-selected unitigs\n\nTen repeated random holdouts; laboratory R/S labels. Established combined architecture and 100-epoch/patience15 schedule. Training schedule differs from original GNN comparator.\n\n'+summary.round(3).to_string()+'\n\nTransductive graphs; representative training-pattern unitigs; exploratory follow-up. These splits differ from previous ten-fold runs.\n')
    save(OUT/'complete.json',dict(status='complete',fits=60,seconds=time.monotonic()-started,metrics_sha256=sha(OUT/'metrics.csv')))
    save(OUT/'progress.json',dict(status='complete',completed=60,total=60))
    print('ALL COMBINED RUNS COMPLETE',flush=True)

if __name__=='__main__':main()
