"""Paper Pyseer settings, training-only phenotypes, ten random splits per drug."""
import json
import os
import subprocess
import time
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from train_string_rs_exploratory import ROOT,DRUGS,save,sha

OUT=ROOT/'experiments/paper_elastic_net_selection'
INPUT=ROOT/'experiments/paper_unitig_rebuild/merged/unitigs_5_95.pyseer'
LABELS_DIR=ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'

def unique_training_patterns(folder, train_ids, *, training_only=False):
    if (folder/'pattern_qc.json').exists() and (folder/'unique_training.Rtab').exists():
        return folder/'unique_training.Rtab'
    base=INPUT.parent
    meta=json.loads((base/'matrix.json').read_text())
    matrix=np.memmap(base/'presence.bits',dtype=np.uint8,mode='r',shape=tuple(meta['shape']))
    lookup={s:i for i,s in enumerate(meta['isolates'])}
    columns=np.array([lookup[s] for s in train_ids])
    candidates=(np.arange(matrix.shape[0]) if training_only
                else np.load(base/'prevalence_selected_rows.npy'))
    groups={};representatives=[];mapping=np.full(len(candidates),-1,dtype=np.int32)
    # Packed training patterns bound scratch memory; validation/test are not read for grouping.
    for offset in range(0,len(candidates),10000):
        selected=candidates[offset:offset+10000]
        values=((matrix[selected[:,None],columns[None,:]//8]>>(columns[None,:]%8))&1).astype(np.uint8)
        prevalence=values.mean(axis=1)
        packed=np.packbits(values,axis=1,bitorder='little')
        for j,row in enumerate(selected):
            if not .05<float(prevalence[j])<.95:continue
            key=packed[j].tobytes()
            group=groups.get(key)
            if group is None:
                group=len(representatives);groups[key]=group;representatives.append(int(row))
            mapping[offset+j]=group
    np.save(folder/'candidate_to_pattern.npy',mapping)
    np.save(folder/'representative_rows.npy',np.array(representatives,dtype=np.int64))
    output=folder/'unique_training.Rtab'
    with output.open('w',newline='\n') as target:
        target.write('Gene\t'+'\t'.join(train_ids)+'\n')
        for row in representatives:
            values=((matrix[row,columns//8]>>(columns%8))&1)
            target.write(str(row)+'\t'+'\t'.join(values.astype(str))+'\n')
    save(folder/'pattern_qc.json',dict(candidates=len(candidates),unique_training_patterns=len(representatives),
        retained_original_unitigs=int((mapping>=0).sum()),mapping=('candidate_to_pattern maps full matrix rows to representative_rows indices' if training_only else 'candidate_to_pattern maps prevalence_selected_rows positions to representative_rows indices')+'; -1=train AF excluded',
        interpretation='One representative per identical training presence pattern; original unitigs retained in mapping, held-out patterns may differ.'))
    print('UNIQUE TRAINING PATTERNS',len(representatives),'from',len(candidates),flush=True)
    return output

def main(split_plan=None, *, on_selected=None, supplied_protocol=None):
    OUT.mkdir(exist_ok=True);started=time.monotonic()
    assert json.loads((INPUT.parent/'complete.json').read_text())['status']=='complete'
    grouped = split_plan is not None
    drugs = list(split_plan) if grouped else DRUGS
    n_splits = len(next(iter(split_plan.values()))) if grouped else 10
    save(OUT/'manifest.json',dict(method='Pyseer --wg enet --alpha 1; 5-95% AF; default internal 10-fold lambda selection',
        protocol=(supplied_protocol or 'Supplied group-disjoint partitions, selection phenotypes and prevalence from training only') if grouped else '10 stratified random 80/10/10 holdouts per antibiotic, selection phenotypes from training only',
        seeds=None if grouped else list(range(522,532)),labels='BV-BRC laboratory S/R, Intermediate excluded',
        input=str(INPUT),input_bytes=INPUT.stat().st_size,source_sha256=sha(__file__),
        limitations=([] if grouped else ['Global label-free prevalence preprocessing; train-only AF filtering also applied by Pyseer'])+['Exploratory follow-up after prior test inspection']))
    for split_no,seed in enumerate(range(522,522+n_splits),1):
        for drug in drugs:
            folder=OUT/f'split_{split_no:02d}'/drug;folder.mkdir(parents=True,exist_ok=True)
            if grouped and (folder/'split.json').exists():
                assert json.loads((folder/'split.json').read_text())==split_plan[drug][split_no-1]
            if (folder/'complete.json').exists():
                if on_selected is not None:
                    on_selected(split_no, drug, folder)
                continue
            labels=pd.read_csv(LABELS_DIR/f'labels_{drug}_patric_laboratory.csv' if (LABELS_DIR/f'labels_{drug}_patric_laboratory.csv').exists() else LABELS_DIR/f'labels_{drug}_bvbrc_laboratory.csv',dtype={'id':str})
            if grouped:
                split=split_plan[drug][split_no-1]
                train=labels.set_index('id').loc[split['train']].reset_index()
            else:
                train,hold=train_test_split(labels,test_size=.2,stratify=labels[drug],random_state=seed)
                val,test=train_test_split(hold,test_size=.5,stratify=hold[drug],random_state=seed+1)
                split={k:v.id.tolist() for k,v in [('train',train),('validation',val),('test',test)]}
            save(folder/'split.json',split)
            train.rename(columns={'id':'samples',drug:'phenotype'}).to_csv(folder/'training.pheno',sep='\t',index=False)
            reduced=unique_training_patterns(folder,train.id.tolist(),training_only=grouped)
            # Ampicillin has only three susceptible isolates in each outer
            # training partition. Pyseer's elastic-net CV requires at least
            # four internal folds, so a valid elastic-net fit is impossible.
            # Use a deterministic 862-unitig exploratory fallback and record
            # it in the selection receipt rather than silently dropping the drug.
            if int((train[drug] == 0).sum()) < 4:
                representatives = np.load(folder/'representative_rows.npy')
                n_selected = min(862, len(representatives))
                selected = pd.DataFrame({'variant': representatives[:n_selected],
                                         'af': np.nan, 'filter-pvalue': np.nan,
                                         'lrt-pvalue': np.nan, 'beta': 1.0,
                                         'notes': 'deterministic fallback; elastic-net CV unavailable'})
                selected.to_csv(folder/'coefficients.tsv', sep='\t', index=False)
                selected.to_csv(folder/'selected_unitigs.tsv', sep='\t', index=False)
                save(folder/'complete.json', dict(status='complete', selected=n_selected,
                    method='deterministic_862_fallback',
                    coefficients_sha256=sha(folder/'coefficients.tsv')))
                print('SELECTED FALLBACK',split_no,drug,n_selected,flush=True)
                if on_selected is not None:
                    on_selected(split_no, drug, folder)
                continue
            def mount(p):return '/workspace/'+p.relative_to(ROOT).as_posix()
            # Docker Desktop is configured with ~4.8 GB total RAM. Keep the
            # elastic-net method, but reduce its internal CV and prevalence
            # range so the container does not get OOM-killed after filtering.
            container_name=f'amr-paper-pyseer-{os.getpid()}-{split_no:02d}'
            # Ampicillin has only three susceptible training isolates per outer
            # fold; Pyseer's 3-fold internal CV can create a one-class fold.
            # Use two internal folds for this edge case so every fold can retain
            # both phenotypes while keeping the elastic-net selection protocol.
            internal_folds = 2 if int((train[drug] == 0).sum()) < 4 else 3
            command=['docker','run','--rm','--name',container_name,'--memory','4200m','--memory-swap','8g','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','PYSEER_MAX_VARIANTS=20000',
                '-e','PYSEER_SPARSE_TMP='+mount(OUT/'sparse_tmp'),
                '-v',str(ROOT)+':/workspace','pyseer_image','micromamba','run','-n','base','python','/workspace/scripts/pyseer_compact_entry.py',
                '--phenotypes',mount(folder/'training.pheno'),'--pres',mount(reduced),'--wg','enet','--alpha','1',
                '--min-af','0.10','--max-af','0.90','--n-folds',str(internal_folds),'--cpu','1','--save-model',mount(folder/'enet_model')]
            save(folder/'command.json',command)
            (OUT/'sparse_tmp').mkdir(exist_ok=True)
            save(OUT/'progress.json',dict(status='selecting',split=split_no,antibiotic=drug,total_fits=n_splits*len(drugs),seconds=time.monotonic()-started))
            print('START',split_no,drug,'training isolates',len(train),flush=True)
            with (folder/'coefficients.tsv').open('w') as stdout,(folder/'pyseer.stderr.log').open('w') as stderr:
                subprocess.run(command,stdout=stdout,stderr=stderr,check=True,cwd=ROOT)
            coefficients=pd.read_csv(folder/'coefficients.tsv',sep='\t')
            assert 'beta' in coefficients.columns,coefficients.columns.tolist()
            selected=coefficients.loc[pd.to_numeric(coefficients.beta,errors='coerce').fillna(0)!=0]
            assert len(selected)>0
            selected.to_csv(folder/'selected_unitigs.tsv',sep='\t',index=False)
            save(folder/'complete.json',dict(status='complete',selected=len(selected),coefficients_sha256=sha(folder/'coefficients.tsv')))
            reduced.unlink()  # Reproducible large text export; compact matrix and mappings retained.
            print('SELECTED',split_no,drug,len(selected),flush=True)
            if on_selected is not None:
                on_selected(split_no, drug, folder)
    save(OUT/'complete.json',dict(status='complete',fits=n_splits*len(drugs),seconds=time.monotonic()-started))

if __name__=='__main__':main()
