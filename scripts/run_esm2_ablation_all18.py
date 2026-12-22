"""Unified runner for ESM-2 branch ablations across all 18 antibiotics.

Examples:
  python scripts/run_esm2_ablation_all18.py --ablation without_smiles --folds 10
  python scripts/run_esm2_ablation_all18.py --ablation without_amr --folds 2
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ablation',choices=['full','without_smiles','without_amr','without_esm','genomic_only','amr_only'],required=True); ap.add_argument('--folds',type=int,default=10); ap.add_argument('--max-epochs',type=int,default=100); ap.add_argument('--patience',type=int,default=15); args=ap.parse_args()
    common=['--folds',str(args.folds),'--max-epochs',str(args.max_epochs),'--patience',str(args.patience),'--ablation',args.ablation]
    scripts=['scripts/train_amr_esm2_smiles_10fold.py','scripts/train_amr_esm2_remaining_10fold.py','scripts/train_amr_esm2_levo_imipenem_10fold.py']
    for script in scripts:
        cmd=[sys.executable,script]+common
        subprocess.run(cmd,cwd=ROOT,check=True)
    out=ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_all18'; out.mkdir(parents=True,exist_ok=True); sources=[ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_original_{args.folds}fold/metrics.csv',ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_remaining_{args.folds}fold/metrics.csv',ROOT/f'experiments/amr_esm2_ablation_{args.ablation}_levo_imipenem_{args.folds}fold/metrics.csv']; frames=[pd.read_csv(p) for p in sources if p.exists()];
    if not frames: raise FileNotFoundError('No metrics generated')
    frame=pd.concat(frames,ignore_index=True).drop_duplicates(['antibiotic','fold','model']).sort_values(['antibiotic','fold']); frame.to_csv(out/'metrics.csv',index=False); cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; frame.groupby('antibiotic')[cols].agg(['mean','std']).to_csv(out/'summary.csv'); (out/'manifest.json').write_text(json.dumps({'status':'complete','ablation':args.ablation,'folds':args.folds,'antibiotics':sorted(frame.antibiotic.unique()),'n_antibiotics':int(frame.antibiotic.nunique()),'n_records':int(len(frame)),'sources':[str(p.relative_to(ROOT)) for p in sources if p.exists()]},indent=2)); print(frame.groupby('antibiotic')[cols].mean().round(3).to_string())
if __name__=='__main__': main()
