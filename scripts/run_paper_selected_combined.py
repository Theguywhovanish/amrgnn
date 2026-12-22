"""Build and run the paired-split combined-pipeline extension."""
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=(ROOT/'scripts/train_paper_selected_genomic.py').read_text()
    source=source.replace("OUT=ROOT/'experiments/paper_selected_original_gnn'","OUT=ROOT/'experiments/paper_selected_combined'")
    source=source.replace('from torch import nn','from torch import nn\nfrom train_combined_antibiotic_comparison import train_model\nfrom train_combined_amr_pilot import prepare_annotations\nfrom train_string_rs_exploratory import load_inputs')
    source=source.replace("    scores=[]", "    all_ids,all_genes,adjacency=load_inputs(device)\n    gene_lookup={s:i for i,s in enumerate(all_ids)}\n    scores=[]")
    a=source.index('            seed=522+number-1;');b=source.index('            truth=y[parts[2]]',a)
    source=source[:a]+'''            genes=all_genes[[gene_lookup[s] for s in ids]]
            extra,vocabulary,annotation_hashes,qc=prepare_annotations(ids,split,folder)
            measured,p=train_model('combined_amr_virulence',drug,folder,x,graphs,genes,adjacency,extra,
                y.cpu().numpy(),parts,device,False,OUT/'current_training.json')
            best_epoch=measured['best_epoch']
            history=json.loads((folder/'combined_amr_virulence_history.json').read_text())
            save(folder/'training_summary.json',measured)
''' +source[b:]
    source=source.replace("model='original_gnn_pyseer_unitigs'","model='combined_pyseer_unitigs'")
    source=source.replace('del model,optimizer,x,y,graphs','del x,y,graphs,genes,extra')
    source=source.replace('Native PyTorch equivalent of original dual two-layer GCN128, LayerNorm, dropout.5, rank4 LMF','Dual GCN128+rank4 LMF embedding32, STRING GNN embedding32, train-vocabulary AMR/virulence embedding32, fused classifier')
    source=source.replace('Original config: Adam .001, no weight decay; MultiStepLR milestones50,100 gamma.1; full graph; 200 epochs; best validation BCE checkpoint','Established combined protocol: Adam .001 weight_decay .0001; clip5; batch32; max100 epochs; patience15; best validation weighted logloss; seed222')
    source=source.replace('Original AMR-GNN with Pyseer-selected unitigs','Combined pipeline with Pyseer-selected unitigs')
    source=source.replace('Original architecture and 200-epoch optimization schedule.','Established combined architecture and 100-epoch/patience15 schedule. Training schedule differs from original GNN comparator.')
    source=source.replace('ALL ORIGINAL GNN RUNS COMPLETE','ALL COMBINED RUNS COMPLETE')
    path=ROOT/'scripts/train_paper_selected_combined_generated.py'
    compile(source,str(path),'exec');path.write_text(source)
    subprocess.run([sys.executable,'-u',str(path)],cwd=ROOT,check=True)

if __name__=='__main__':main()
