from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'experiments/paired_esm2_ablation_stats'; OUT.mkdir(parents=True,exist_ok=True)
paths={'full':'experiments/amr_esm2_ablation_full_all18/metrics.csv','without_smiles':'experiments/amr_esm2_ablation_without_smiles_all18/metrics.csv','without_esm':'experiments/amr_esm2_ablation_without_esm_all18/metrics.csv','without_amr':'experiments/amr_esm2_ablation_without_amr_all18/metrics.csv'}
frames={k:pd.read_csv(ROOT/v) for k,v in paths.items()}; sh=[]
for p in ['experiments/amr_esm2_ablation_full_original_10fold_shuffled/metrics.csv','experiments/amr_esm2_ablation_full_remaining_10fold_shuffled/metrics.csv','experiments/amr_esm2_ablation_full_levo_imipenem_10fold_shuffled/metrics.csv']:
    q=ROOT/p
    if q.exists(): sh.append(pd.read_csv(q))
frames['shuffled']=pd.concat(sh,ignore_index=True)
keys=['antibiotic','fold']; metrics=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity','mcc']; rows=[]
for model in ['without_smiles','without_esm','without_amr','shuffled']:
    a=frames['full'].set_index(keys); b=frames[model].set_index(keys); common=a.index.intersection(b.index)
    for metric in metrics:
        d=(b.loc[common,metric]-a.loc[common,metric]).to_numpy(); stat,p=wilcoxon(d) if np.any(d) else (0,1)
        rows.append({'comparison':model+' vs full','metric':metric,'n_pairs':len(d),'full_mean':a.loc[common,metric].mean(),'comparison_mean':b.loc[common,metric].mean(),'delta_mean':d.mean(),'delta_std':d.std(ddof=1),'wilcoxon_p':p})
pd.DataFrame(rows).to_csv(OUT/'paired_deltas_wilcoxon.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
