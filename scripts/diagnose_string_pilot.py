"""Inspect real cached alignments without changing production mapping thresholds."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/gene_string_linux_pilot'

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))

def main():
    status = rows(OUT / 'processing_status.tsv')
    nodes = rows(OUT / 'nodes.tsv')
    split = json.loads((OUT / 'split.json').read_text())['assignments']
    calls = {}
    for state in status:
        if state['status'] != 'success':
            continue
        folder = ROOT / state['folder']
        for call in rows(folder / 'gene_calls.tsv'):
            if call['local_protein_id']:
                calls[state['isolate_id'] + '|' + call['local_protein_id']] = call
    manifest = json.loads((OUT / 'mapping_manifest.json').read_text())
    # Only the query set matching the current mapping is eligible for diagnosis.
    mapped = rows(OUT / 'protein_string_mapping.tsv')
    expected = {r['isolate_id'] + '|' + r['local_protein_id'] for r in mapped}
    candidates = []
    for path in (OUT / 'protein_mapping').glob('*/hits.tsv'):
        query = path.parent / 'queries.faa'
        ids = {line[1:].strip().split()[0] for line in query.read_text().splitlines() if line.startswith('>')}
        if ids == expected:
            candidates.append(path)
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one current alignment cache, got {len(candidates)}')
    hits = defaultdict(list)
    with candidates[0].open() as stream:
        for line in stream:
            q, target, identity, qs, qe, ql, ss, se, sl, score, ev = line.rstrip().split('\t')
            hits[q].append(dict(target=target, identity=float(identity),
                query_coverage=100*(abs(int(qe)-int(qs))+1)/int(ql),
                target_coverage=100*(abs(int(se)-int(ss))+1)/int(sl), bitscore=float(score)))
    diagnostics = []
    for node in nodes:
        gene = node['canonical_gene_id']
        queries = [q for q,c in calls.items() if c['canonical_gene_id']==gene
                   and c['status']=='detected_integrity_unverified'
                   and split[c['isolate_id']]=='train']
        all_hits = [h for q in queries for h in hits[q]]
        symbols = sorted({calls[q]['gene_symbol'] for q in queries})
        best = max(all_hits, key=lambda h:h['bitscore']) if all_hits else {}
        passing = [h for h in all_hits if min(h['identity'],h['query_coverage'],h['target_coverage'])>=90]
        reason = 'mapped' if node['mapping_status']=='clear' else (
            'no_reported_alignment' if not all_hits else 'alignment_below_threshold')
        diagnostics.append(dict(canonical_gene_id=gene, gene_symbols=';'.join(symbols),
            mapping_status=node['mapping_status'], train_loci=len(queries), reason=reason,
            **{f'best_{k}':best.get(k,'') for k in ['target','identity','query_coverage','target_coverage']},
            passing_targets_90=len({h['target'] for h in passing})))
    destination = OUT / 'mapping_diagnosis.tsv'
    with destination.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(diagnostics[0]),delimiter='\t')
        writer.writeheader();writer.writerows(diagnostics)
    sensitivity=[]
    for identity,coverage in [(90,90),(80,90),(80,80),(70,80)]:
        clear=ambiguous=unmapped_count=0
        for node in nodes:
            targets={h['target'] for q,c in calls.items()
                     if c['canonical_gene_id']==node['canonical_gene_id']
                     and c['status']=='detected_integrity_unverified'
                     and split[c['isolate_id']]=='train'
                     for h in hits[q] if h['identity']>=identity
                     and h['query_coverage']>=coverage and h['target_coverage']>=coverage}
            clear+=len(targets)==1; ambiguous+=len(targets)>1; unmapped_count+=not targets
        sensitivity.append(dict(identity=identity,coverage=coverage,clear=clear,ambiguous=ambiguous,unmapped=unmapped_count))
    reference_pairs=set()
    gene_target={n['canonical_gene_id']:n['string_ids'] for n in nodes if n['mapping_status']=='clear'}
    for edge in rows(OUT / 'edges.tsv'):
        reference_pairs.add(tuple(sorted([gene_target[edge['source']],gene_target[edge['target']]])))
    distinct_targets=set(gene_target.values())
    links=ROOT/'data/string/272620.v12.0/272620.protein.links.v12.0.txt.gz'
    edge_sensitivity={str(score):set() for score in [400,700,900]}
    with gzip.open(links,'rt') as stream:
        next(stream)
        for line in stream:
            a,b,score=line.split()
            if a in distinct_targets and b in distinct_targets and a!=b:
                for cutoff,pairs in edge_sensitivity.items():
                    if int(score)>=int(cutoff):pairs.add(tuple(sorted([a,b])))
    summary=dict(node_count=len(nodes), clear_nodes=len(gene_target),
        distinct_reference_proteins=len(distinct_targets), projected_gene_edges=len(rows(OUT/'edges.tsv')),
        distinct_reference_edges=len(reference_pairs),
        reasons=dict(Counter(r['reason'] for r in diagnostics)), threshold_sensitivity=sensitivity,
        reference_edges_by_score={k:len(v) for k,v in edge_sensitivity.items()},
        alignment_cache=str(candidates[0].relative_to(ROOT)),
        note='Exploratory cached-hit diagnosis only. Production thresholds and graph unchanged. No alignment does not prove gene absence.')
    (OUT/'mapping_diagnosis.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
