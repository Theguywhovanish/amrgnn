"""Whole-proteome STRING pilot using validated annotations and a fixed reference.

Does not change the AMR-only graph or use phenotype labels. Run in the existing
Linux container from /work with PYTHONPATH=src.
"""
import argparse
import collections
import hashlib
import json
import shutil
from pathlib import Path

from gene_string.annotation import successful_folders
from gene_string.common import (command, digest, fasta, fingerprint, open_text,
    read_table, required, save_json, verify_checksums, write_table)
from gene_string.string_graph import validate_string


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='conf/gene_string/kpn_linux_pilot.json')
    parser.add_argument('--output', default='experiments/gene_string_context_pilot')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    source = Path(cfg['output'])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    references, reference_ids = validate_string(cfg)
    folders = successful_folders(source)
    if len(folders) != 12:
        raise RuntimeError('This comparison requires exactly 12 successful pilot annotations')
    input_paths = [source/'processing_status.tsv', source/'isolate_order.tsv',
                   source/'gene_presence.tsv', *references.values(),
                   *[f/'annotation/annotation.faa' for f in folders.values()]]
    inputs = {str(p): digest(required(p)) for p in input_paths}
    versions = command_version(cfg['tools']['diamond'])
    settings = dict(identity=90, query_coverage=90, target_coverage=90,
                    string_score=cfg['thresholds']['string_score'])
    manifest = dict(inputs=inputs, settings=settings, diamond=versions,
                    script_sha256=digest(__file__), config_sha256=digest(args.config))
    save_json(out/'input_manifest.json', manifest, immutable=True)
    if (out/'complete.json').exists():
        complete=json.loads((out/'complete.json').read_text())
        verify_checksums(complete['outputs'], 'context outputs')
        print((out/'REPORT.md').read_text(),flush=True)
        return
    # Exact sequence deduplication reduces search cost, not reference vocabulary.
    sequences, queries, unique_by_isolate = {}, [], collections.defaultdict(dict)
    for isolate, folder in sorted(folders.items()):
        for protein, raw_sequence in fasta(folder/'annotation/annotation.faa'):
            sequence=raw_sequence.rstrip('*')
            key='seq_'+hashlib.sha256(sequence.encode()).hexdigest()
            sequences[key]=sequence
            queries.append(dict(isolate_id=isolate,local_protein_id=protein,query_id=key))
            unique_by_isolate[isolate][protein]=key
    write_table(out/'query_manifest.tsv',queries,['isolate_id','local_protein_id','query_id'])
    query=out/'queries.faa'
    query.write_text(''.join('>'+k+'\n'+v+'\n' for k,v in sorted(sequences.items())))
    reference=out/'reference.faa'
    reference.write_text(''.join('>'+k+'\n'+v+'\n' for k,v in fasta(references['sequences'])))
    print(f'Proteins: {len(queries)}; distinct sequences: {len(sequences)}; STRING reference: {len(reference_ids)}',flush=True)
    hits=out/'hits.tsv'
    alignment_signature=fingerprint(dict(query=digest(query),reference=digest(reference),
        tool=versions,settings=settings,threads=cfg['threads'],block_size=0.25))
    marker=out/'alignment_complete.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['signature']!=alignment_signature or saved['hits_sha256']!=digest(hits):
            raise RuntimeError('Alignment cache differs; use a new output folder')
    else:
        command([cfg['tools']['diamond'],'makedb','--in',reference,'--db',out/'reference'],out/'diamond.log',cfg['timeout_seconds'])
        command([cfg['tools']['diamond'],'blastp','--query',query,'--db',out/'reference',
            '--out',hits,'--threads',str(cfg['threads']),'--sensitive','--block-size','0.25',
            '--max-target-seqs','0','--max-hsps','1','--outfmt','6','qseqid','sseqid','pident',
            'qstart','qend','qlen','sstart','send','slen','bitscore','evalue'],out/'diamond.log',cfg['timeout_seconds'])
        save_json(marker,dict(signature=alignment_signature,hits_sha256=digest(hits)))
    passing=collections.defaultdict(dict)
    with hits.open() as stream:
        for line in stream:
            q,target,identity,qs,qe,ql,ss,se,sl,bitscore,evalue=line.rstrip().split('\t')
            qc=100*(abs(int(qe)-int(qs))+1)/int(ql)
            tc=100*(abs(int(se)-int(ss))+1)/int(sl)
            if target not in reference_ids or q not in sequences:
                raise RuntimeError('Alignment contains unexpected identifiers')
            if float(identity)>=90 and qc>=90 and tc>=90:
                passing[q][target]=dict(identity=identity,query_coverage=qc,target_coverage=tc)
    mapping=[]
    certain,uncertain=collections.defaultdict(set),collections.defaultdict(set)
    counts=collections.defaultdict(collections.Counter)
    for row in queries:
        targets=passing[row['query_id']]
        status='clear' if len(targets)==1 else 'ambiguous' if targets else 'unmapped'
        counts[row['isolate_id']][status]+=1
        if status=='clear':certain[row['isolate_id']].update(targets)
        elif status=='ambiguous':uncertain[row['isolate_id']].update(targets)
        for target in sorted(targets) if targets else ['']:
            mapping.append(dict(**row,string_id=target,status=status,**(targets.get(target) or
                dict(identity='',query_coverage='',target_coverage=''))))
    write_table(out/'protein_string_mapping.tsv',mapping,list(mapping[0]))
    # Reference vocabulary is external and fixed; no nodes selected from test labels.
    ids=sorted(reference_ids)
    info={}
    with open_text(references['info']) as stream:
        header=stream.readline().rstrip().split('\t')
        for line in stream:
            fields=dict(zip(header,line.rstrip().split('\t')))
            info[line.split('\t')[0]]=fields.get('preferred_name','')
    write_table(out/'nodes.tsv',[dict(index=i,string_id=k,preferred_name=info.get(k,'')) for i,k in enumerate(ids)],['index','string_id','preferred_name'])
    edges={}
    with open_text(references['links']) as stream:
        next(stream)
        for line in stream:
            a,b,score=line.split()
            if a not in reference_ids or b not in reference_ids or not 0<=int(score)<=1000:
                raise RuntimeError('Invalid reference edge')
            if a!=b and int(score)>=settings['string_score']:
                pair=tuple(sorted([a,b]));edges[pair]=max(edges.get(pair,0),int(score))
    write_table(out/'edges.tsv',[dict(source=a,target=b,combined_score=v,weight=v/1000) for (a,b),v in sorted(edges.items())],['source','target','combined_score','weight'])
    order=read_table(source/'isolate_order.tsv')
    def presence():
        for row in order:
            isolate=row['isolate_id']
            yield dict(isolate_id=isolate,**{gene:('NA' if isolate not in folders or
                (gene in uncertain[isolate] and gene not in certain[isolate]) else
                int(gene in certain[isolate])) for gene in ids})
    write_table(out/'gene_presence.tsv',presence(),['isolate_id',*ids])
    shutil.copyfile(source/'gene_presence.tsv',out/'amr_virulence_presence.tsv')
    observed=set().union(*certain.values())
    observed_edges=[(a,b) for a,b in edges if a in observed and b in observed]
    adjacent=collections.defaultdict(set)
    for a,b in observed_edges:adjacent[a].add(b);adjacent[b].add(a)
    seen=set();components=[]
    for node in observed:
        if node in seen:continue
        stack=[node];seen.add(node);size=0
        while stack:
            u=stack.pop();size+=1
            for v in adjacent[u]-seen:seen.add(v);stack.append(v)
        components.append(size)
    total=collections.Counter()
    for values in counts.values():total.update(values)
    per_isolate=[dict(isolate_id=i,proteins=sum(counts[i].values()),**{k:counts[i][k] for k in ['clear','ambiguous','unmapped']},
        reference_genes_present=len(certain[i]),ambiguous_reference_features=len(uncertain[i]-certain[i]),
        active_edges=sum(a in certain[i] and b in certain[i] for a,b in edges)) for i in sorted(folders)]
    write_table(out/'isolate_qc.tsv',per_isolate,list(per_isolate[0]))
    qc=dict(processed_isolates=len(folders),total_isolates=len(order),missing_rows=len(order)-len(folders),
        proteins=len(queries),distinct_query_sequences=len(sequences),mapping_counts=dict(total),
        clear_protein_fraction=total['clear']/len(queries),reference_nodes=len(ids),reference_edges=len(edges),
        observed_nodes=len(observed),observed_induced_edges=len(observed_edges),
        observed_isolated_nodes=sum(not adjacent[n] for n in observed),
        observed_components=len(components),largest_observed_component=max(components,default=0),
        presence_shape=[len(order),len(ids)],thresholds=settings,reference_vocabulary='external_fixed',
        absence_semantics='0=not confidently detected; ambiguous candidate=NA unless another clear locus supports presence; unprocessed isolate=NA',
        interpretation='functional association prior, not expression, regulatory interaction or proof of direct physical interaction',
        supervised_training='not run; phenotype source/units unverified')
    save_json(out/'graph_qc.json',qc)
    old=json.loads((source/'graph_qc.json').read_text())
    report=f'''# Whole-proteome STRING pilot

Real annotations reused: {len(folders)} isolates. No additional genomes annotated. No supervised model trained.

| Measure | AMR/virulence-only pilot | Whole-proteome context pilot |
|---|---:|---:|
| Vocabulary nodes | {old['nodes']} canonical accession nodes | {len(ids)} external reference nodes |
| Distinct reference proteins with clear support | 7 | {len(observed)} |
| Distinct reference edges among supported targets | 1 | {len(observed_edges)} |

Protein mapping: {dict(total)}, out of {len(queries)} proteins ({len(sequences)} unique sequences).

The full fixed reference graph has {len(edges)} undirected edges at score >=700. The observed induced graph has {len(observed_edges)} edges, {len(components)} components, {sum(not adjacent[n] for n in observed)} isolated nodes and largest component size {max(components,default=0)}. Greater graph connectivity is not evidence of improved prediction.

The presence matrix is {len(order)} x {len(ids)}. Only {len(folders)} rows have annotations. Other rows remain NA. Ambiguous candidate targets remain NA unless a separate uniquely mapped protein supports presence. A 0 means no qualifying detection, not proven biological absence.

Original AMR/virulence presence features are retained separately in amr_virulence_presence.tsv, including genes that have no STRING mapping. The external STRING vocabulary is fixed and uses no phenotype labels. The reference is one KPN strain, so accessory/novel genes can still be missing.

Mapping uses protein amino acid alignments at identity >=90% and query/target coverage >=90%. Unique passing homologues are not asserted to be orthologues. Distinct proteins mapping to the same reference node yield one presence feature. Allele-level AMR features remain in the separate original matrix.

Use graph_qc.json, isolate_qc.tsv, protein_string_mapping.tsv and input_manifest.json for exact counts and provenance. There are no new AUROC/F1 results.
'''
    (out/'REPORT.md').write_text(report)
    verify_checksums(inputs,'context input')
    output_names=['nodes.tsv','edges.tsv','gene_presence.tsv','amr_virulence_presence.tsv',
        'graph_qc.json','isolate_qc.tsv','protein_string_mapping.tsv','REPORT.md']
    save_json(out/'complete.json',dict(input_manifest_sha256=digest(out/'input_manifest.json'),
        outputs={str(out/n):digest(out/n) for n in output_names}))
    print(json.dumps(qc,indent=2),flush=True)


def command_version(executable):
    import subprocess
    return subprocess.check_output([executable,'version'],text=True).strip()


if __name__=='__main__':main()
