"""Paired ten-fold comparison of baseline, SMILES, and gene-drug models."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
DRUGS6=['Ceftriaxone','Ciprofloxacin','Gentamicin','Meropenem','Tetracycline','Tobramycin']
DRUGS10=['Amikacin','Aztreonam','Cefazolin','Cefepime','Cefoxitin','Ceftazidime','Cefuroxime','Nitrofurantoin','Piperacillin','Trimethoprim']

def baseline_rows(drugs):
    rows=[]
    root='laboratory_10fold_three_models' if drugs==DRUGS6 else 'laboratory_10fold_remaining_patric_10'
    for fold in range(1,11):
        for d in drugs:
            p=ROOT/f'experiments/{root}/models/fold_{fold:02d}/{d}/without_STRING/metrics.json'
            r=json.loads(p.read_text()); r.update(antibiotic=d,fold=fold,model='Without STRING'); rows.append(r)
    return pd.DataFrame(rows)

def summarize(base, smi, inter):
    cols=['auroc','balanced_accuracy','resistant_f1','resistant_recall','specificity']
    allrows=[]
    for d in sorted(set(base.antibiotic)):
        b=base[base.antibiotic==d].sort_values('fold'); s=smi[smi.antibiotic==d].sort_values('fold'); i=inter[inter.antibiotic==d].sort_values('fold') if inter is not None else None
        for model,df in [('SMILES gated',s),('Gene-drug interaction',i)]:
            if df is None or len(df)==0: continue
            for c in cols:
                delta=df[c].to_numpy()-b[c].to_numpy(); stat,p=wilcoxon(delta,alternative='two-sided',zero_method='wilcox') if np.any(delta!=0) else (0,1)
                allrows.append(dict(antibiotic=d,model=model,metric=c,baseline_mean=b[c].mean(),model_mean=df[c].mean(),delta_mean=delta.mean(),delta_std=delta.std(ddof=1),wilcoxon_p=p))
    return pd.DataFrame(allrows)

def main():
    out=ROOT/'experiments/paired_random_comparison'; out.mkdir(parents=True,exist_ok=True); results=[]
    for drugs,smi_path,inter_path in [(DRUGS6,'experiments/amr_smiles_gated_10fold/metrics.csv',None),(DRUGS10,'experiments/amr_smiles_gated_remaining_10fold/metrics.csv','experiments/gene_drug_interaction_10fold/metrics.csv')]:
        b=baseline_rows(drugs); s=pd.read_csv(ROOT/smi_path); i=pd.read_csv(ROOT/inter_path) if inter_path else None; results.append(summarize(b,s,i))
    report=pd.concat(results,ignore_index=True); report.to_csv(out/'paired_comparison.csv',index=False); report.groupby(['model','metric'])[['baseline_mean','model_mean','delta_mean','wilcoxon_p']].mean().to_csv(out/'overall_summary.csv');
    print(report.groupby(['model','metric'])[['baseline_mean','model_mean','delta_mean','wilcoxon_p']].mean().round(4).to_string())

if __name__=='__main__': main()
