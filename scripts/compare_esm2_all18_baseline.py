from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
e=pd.read_csv(ROOT/'experiments/amr_esm2_all_18/metrics.csv')
a=pd.read_csv(ROOT/'experiments/laboratory_10fold_three_models/fold_metrics.csv')
b=pd.read_csv(ROOT/'experiments/laboratory_10fold_remaining_patric_10/fold_metrics.csv')
b=b[b.model.str.lower().str.replace(' ','_').str.contains('baseline')]
base=pd.concat([a[a.model=='Baseline GNN'],b],ignore_index=True)
cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']
x=e.groupby('antibiotic')[cols].mean().add_suffix('_esm2')
y=base.groupby('antibiotic')[cols].mean().add_suffix('_baseline')
z=x.join(y,how='inner')
for c in cols: z[c+'_delta']=z[c+'_esm2']-z[c+'_baseline']
z.to_csv(ROOT/'experiments/amr_esm2_all_18/vs_baseline.csv')
print(z[[c+'_delta' for c in cols]].round(3).to_string())
print('mean_delta',z[[c+'_delta' for c in cols]].mean().round(3).to_dict())
