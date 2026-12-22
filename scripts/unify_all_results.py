"""Create unified fold-level and mean/std result tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/unified_results'; OUT.mkdir(parents=True,exist_ok=True)
frames=[]
def add(path, model, split='random_10fold'):
    p=ROOT/path
    if not p.exists(): return
    df=pd.read_csv(p)
    if 'model' not in df: df['model']=model
    else: df['model']=model
    df['split_type']=split; df['source_file']=str(path)
    frames.append(df)

# Fold-level random-split experiments
add('experiments/amr_esm2_all_18/metrics.csv','ESM2 full')
add('experiments/amr_esm2_ablation_without_smiles_all18/metrics.csv','ESM2 without SMILES')
add('experiments/amr_esm2_ablation_without_amr_all18/metrics.csv','ESM2 without AMRFinder')
add('experiments/amr_esm2_ablation_without_esm_all18/metrics.csv','ESM2 without ESM2')
add('experiments/amr_esm2_ablation_full_original_10fold_shuffled/metrics.csv','ESM2 shuffled control')
add('experiments/amr_esm2_ablation_full_remaining_10fold_shuffled/metrics.csv','ESM2 shuffled control')
add('experiments/amr_esm2_ablation_full_levo_imipenem_10fold_shuffled/metrics.csv','ESM2 shuffled control')
base_root=ROOT/'experiments/laboratory_10fold_three_models/models'
base_rows=[]
for p in base_root.glob('fold_*/**/metrics.json'):
    try:
        import json
        r=json.loads(p.read_text()); r['model']=r.get('model',p.parent.name); r['source_file']=str(p.relative_to(ROOT)); r['split_type']='random_10fold'; base_rows.append(r)
    except Exception: pass
if base_rows: frames.append(pd.DataFrame(base_rows))
gene=ROOT/'experiments/feature_engineering_amr_vf/metrics.csv'
if gene.exists():
    d=pd.read_csv(gene); d['model']='Gene logistic baseline'; d['fold']=d['split']; d['split_type']='random_60split'; d['source_file']=str(gene.relative_to(ROOT)); frames.append(d)

# Grouped lineage evaluation (summary files are means, without fold rows)
for path in ['experiments/lineage_grouped_amr_smiles_gated/original/summary.csv','experiments/lineage_grouped_amr_smiles_gated/remaining/summary.csv']:
    p=ROOT/path
    if p.exists():
        d=pd.read_csv(p)
        if 'model' in d: d['model']='Lineage-grouped AMR-GNN + SMILES'
        d['split_type']='lineage_grouped'; d['source_file']=str(path); frames.append(d)

if not frames: raise SystemExit('No result files found')
fold=pd.concat(frames,ignore_index=True,sort=False)
fold.to_csv(OUT/'all_fold_and_summary_results.csv',index=False)
metric_cols=[c for c in ['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc','vme','me'] if c in fold.columns]
summary=fold.groupby(['model','split_type','antibiotic'])[metric_cols].agg(['mean','std']).reset_index()
summary.to_csv(OUT/'all_models_summary_mean_std.csv',index=False)
fold.to_pickle(OUT/'all_results.pkl')
print('rows',len(fold),'models',fold.model.nunique(),'antibiotics',fold.antibiotic.nunique())
print(summary[['model','split_type']].drop_duplicates().to_string(index=False))
