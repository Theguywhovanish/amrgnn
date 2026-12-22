"""Exact full-unitig matches to accepted AMR/VF CDS sequences; descriptive only."""
import csv
import json
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from train_string_rs_exploratory import ROOT,save

def main():
    out=ROOT/'experiments/feature_engineering_unitig_mapping';out.mkdir(exist_ok=True);start=time.monotonic()
    selection=ROOT/'experiments/paper_elastic_net_selection';usage=defaultdict(list)
    for folder in selection.glob('split_*/*'):
        if not(folder/'selected_unitigs.tsv').exists():continue
        for row in pd.read_csv(folder/'selected_unitigs.tsv',sep='\t').variant.astype(int):usage[row].append((folder.parent.name,folder.name))
    wanted=set(usage);unitigs={}
    with (ROOT/'experiments/paper_unitig_rebuild/low_memory/unitigs.txt').open() as f:
        for i,line in enumerate(f):
            if i in wanted:unitigs[i]=line.strip().upper()
    sequences=defaultdict(set);status=pd.read_csv(ROOT/'experiments/gene_string_full/processing_status.tsv',sep='\t',dtype=str,keep_default_na=False)
    for count,(_,entry) in enumerate(status.iterrows(),1):
        folder=ROOT/entry.folder.replace('\\','/').removeprefix('/work/')
        with (folder/'gene_calls.tsv').open(encoding='utf-8-sig') as f:calls=list(csv.DictReader(f,delimiter='\t'))
        lookup=defaultdict(set)
        for r in calls:
            if r['call_type']=='gene' and r['status']=='detected_integrity_unverified' and r['category'] in ['AMR','VIRULENCE']:
                lookup[r['local_gene_id']].add((r['canonical_gene_id'],r['gene_symbol'],r['category']))
        paths=list(folder.rglob('*.ffn'));assert len(paths)==1,(entry.isolate_id,paths)
        name=None;parts=[]
        def record():
            if name in lookup:
                sequence=''.join(parts).upper()
                sequences[sequence].update(lookup[name])
        with paths[0].open() as f:
            for line in f:
                if line.startswith('>'):
                    record();name=line[1:].split()[0];parts=[]
                elif name in lookup:parts.append(line.strip())
            record()
        if count%200==0:print('READ CDS',count,flush=True)
    hits=[];matched=set();complement=str.maketrans('ACGTN','TGCAN')
    for row,unitig in unitigs.items():
        reverse=unitig.translate(complement)[::-1]
        for sequence,annotations in sequences.items():
            if unitig in sequence or reverse in sequence:
                matched.add(row)
                for accession,symbol,category in annotations:
                    hits.append(dict(unitig_row=row,unitig_length=len(unitig),accession=accession,gene_symbol=symbol,category=category,match='full_unitig_exact_CDS',uses=len(usage[row])))
    pd.DataFrame(hits,columns=['unitig_row','unitig_length','accession','gene_symbol','category','match','uses']).to_csv(out/'exact_matches.csv',index=False)
    pd.DataFrame([dict(unitig_row=row,split=s,antibiotic=d,matched_annotated_CDS=row in matched) for row,items in usage.items() for s,d in items]).to_csv(out/'selection_mapping_coverage.csv',index=False)
    save(out/'complete.json',dict(status='complete',selected_unique_unitigs=len(unitigs),exact_matched_unitigs=len(matched),unique_annotated_CDS_sequences=len(sequences),seconds=time.monotonic()-start,
        limitation='Descriptive cohort-wide interpretation only, never used to fit features. Unmatched does not mean intergenic or novel: partial, divergent or unannotated matches require alignment.'))
    print('MAPPING COMPLETE',len(matched),'of',len(unitigs),flush=True)

if __name__=='__main__':main()
