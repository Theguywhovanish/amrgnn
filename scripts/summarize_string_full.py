"""Read and verify completed full-cohort feature artifacts, then summarize QC."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/gene_string_full'
CONTEXT=BASE/'context'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    receipt=json.loads((CONTEXT/'complete.json').read_text())
    for name,expected in receipt['outputs'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Output checksum mismatch: '+name)
    values=collections.Counter();isolate_ids=set();all_na=0;n=0
    with (CONTEXT/'gene_presence.tsv').open(newline='') as stream:
        reader=csv.reader(stream,delimiter='\t');header=next(reader)
        for row in reader:
            if len(row)!=len(header) or row[0] in isolate_ids:
                raise RuntimeError('Invalid matrix dimensions or duplicate isolate')
            isolate_ids.add(row[0]);n+=1
            counts=collections.Counter(row[1:])
            if set(counts)-{'0','1','NA'}:raise RuntimeError('Invalid presence value')
            values.update(counts);all_na+=set(counts)=={'NA'}
    if n!=1667 or len(header)-1!=4776 or all_na:
        raise RuntimeError('Full presence matrix is incomplete')
    protein_counts=collections.Counter()
    for isolate in sorted(isolate_ids):
        doc=json.loads((CONTEXT/'isolates'/isolate/'presence.json').read_text())
        protein_counts.update(doc['protein_counts'])
    with (CONTEXT/'edges.tsv').open() as stream:edges=sum(1 for _ in stream)-1
    total=sum(protein_counts.values())
    result=dict(isolates=n,reference_gene_nodes=len(header)-1,reference_edges=edges,
        all_NA_rows=all_na,presence_values=dict(values),proteins=total,
        protein_mapping_counts=dict(protein_counts),clear_protein_fraction=protein_counts['clear']/total,
        output_checksums_verified=True,phenotype_training='not run',
        note='NA cells within processed isolates represent ambiguous candidate mappings. No new AUROC/F1 results.')
    (BASE/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    report=f'''# Full-cohort STRING feature preparation completed

- Annotation and protein mapping completed for {n:,} real isolates.
- Shared fixed reference graph: {len(header)-1:,} nodes and {edges:,} undirected edges.
- Whole-proteome presence matrix: {n:,} x {len(header)-1:,}.
- No entirely unprocessed/NA isolate rows remain.
- Presence entries: {dict(values)}. NA denotes ambiguous candidate mappings, not absence.
- Protein mappings: {dict(protein_counts)} out of {total:,} proteins. Clear mapping fraction: {protein_counts['clear']/total:.2%}.
- Output checksums in context/complete.json match the actual files.

No phenotype model has trained. The separate AMR/virulence matrix retains the 56-node pilot training vocabulary; additional gene_calls remain available for subsequent training-only vocabulary review. The graph is a functional-association prior over reference gene/protein loci. Homology and presence do not prove orthology, expression or clinical resistance.

Final files: context/nodes.tsv, context/edges.tsv, context/gene_presence.tsv and context/amr_virulence_presence_pilot_vocabulary.tsv. Original caller and per-isolate mapping evidence are retained.
'''
    (BASE/'SUMMARY.md').write_text(report)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
