"""Combine ESM-2 results from the original and PATRIC batches."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/amr_esm2_all_18'; OUT.mkdir(parents=True,exist_ok=True)
SOURCES=[ROOT/'experiments/amr_esm2_smiles_10fold/metrics.csv', ROOT/'experiments/amr_esm2_remaining_10fold/metrics.csv', ROOT/'experiments/amr_esm2_levo_imipenem_10fold/metrics.csv']
frames=[]
for p in SOURCES:
    if p.exists(): frames.append(pd.read_csv(p))
if frames:
    allm=pd.concat(frames,ignore_index=True)
    allm=allm.drop_duplicates(['antibiotic','fold','model']).sort_values(['antibiotic','fold'])
    allm.to_csv(OUT/'metrics.csv',index=False)
    cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']
    allm.groupby('antibiotic')[cols].agg(['mean','std']).to_csv(OUT/'summary.csv')
    manifest={'status':'partial' if len(allm['antibiotic'].unique())<18 else 'complete','antibiotics':sorted(allm.antibiotic.unique()),'n_antibiotics':int(allm.antibiotic.nunique()),'n_records':int(len(allm)),'folds_per_antibiotic':allm.groupby('antibiotic').fold.nunique().to_dict(),'source_files':[str(p.relative_to(ROOT)) for p in SOURCES if p.exists()]}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
else: print('No source metrics available yet')
