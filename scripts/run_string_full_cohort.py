"""Resume-capable unlabeled full-cohort annotation and STRING context mapping.

Independent of supervised-training gates: requires the real 12-isolate context
pilot and identical biological settings. Never trains a phenotype model.
Run in the existing container with PYTHONPATH=src, from /work.
"""
import collections
import json
import shutil
import sqlite3
import time
from pathlib import Path

from gene_string.annotation import annotate, successful_folders, database_manifest
from gene_string.audit import audit, doctor
from gene_string.common import (digest, fingerprint, fasta, open_text, read_table,
    required, save_json, verify_checksums, write_table, command)
from gene_string.string_graph import validate_string

ROOT=Path('.')
PILOT=Path('experiments/gene_string_linux_pilot')
CONTEXT=Path('experiments/gene_string_context_pilot')
OUT=Path('experiments/gene_string_full')


def status(stage, state, **details):
    save_json(OUT/'full_run_status.json',dict(stage=stage,status=state,updated=time.time(),
        phenotype_training='not run',**details))
    print(stage,state,details,flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source_config=Path('conf/gene_string/kpn_linux_pilot.json')
    cfg=json.loads(source_config.read_text())
    if cfg['output']!=str(PILOT):
        raise RuntimeError('Pilot output path changed')
    proof=json.loads(required(CONTEXT/'complete.json').read_text())
    verify_checksums(proof['outputs'],'real context pilot')
    if digest(required(CONTEXT/'input_manifest.json'))!=proof['input_manifest_sha256']:
        raise RuntimeError('Context pilot receipt differs')
    context_manifest=json.loads((CONTEXT/'input_manifest.json').read_text())
    if digest(source_config)!=context_manifest['config_sha256']:
        raise RuntimeError('Configuration changed since validated real context pilot')
    verify_checksums(context_manifest['inputs'],'context pilot inputs')
    pilot_folders=successful_folders(PILOT)
    if len(pilot_folders)!=12:
        raise RuntimeError('Expected 12 real successful pilot annotations')
    cfg['output']=str(OUT)
    save_json(OUT/'config.json',cfg,immutable=True)
    save_json(OUT/'run_provenance.json',dict(pilot=str(PILOT),context=str(CONTEXT),
        pilot_complete_sha256=digest(CONTEXT/'complete.json'),source_config_sha256=digest(source_config),
        script_sha256=digest(__file__),purpose='unlabeled full-cohort feature preparation',
        note='No pilot_success.json for supervised training is fabricated. No phenotype training runs.'),immutable=True)
    status('audit','running')
    for name in ['source_manifest.json','split.json']:
        if not (OUT/name).exists():shutil.copyfile(PILOT/name,OUT/name)
    env=doctor(cfg,OUT)
    qc=audit(cfg,OUT)
    if qc['genomes']!=1667 or qc['invalid_genomes'] or qc['missing_genomes']:
        raise RuntimeError('Full source cohort failed audit')
    # Validated cross-directory annotation reuse. Only output location changes.
    # Check source and database identities before creating provenance-bearing pointers.
    pilot_env=json.loads((PILOT/'environment.json').read_text())
    for tool in ['prokka','amrfinder','abricate']:
        if env['tools'][tool]['version']!=pilot_env['tools'][tool]['version']:
            raise RuntimeError('Tool version changed since pilot: '+tool)
    db=database_manifest(cfg)
    pilot_db=json.loads((PILOT/'annotation_qc.json').read_text())['database_manifest']
    if db!=pilot_db:raise RuntimeError('Annotation databases changed since pilot')
    sources=json.loads((OUT/'source_manifest.json').read_text())
    implementation={p.name:digest(p) for p in Path('src/gene_string').glob('*.py')}
    reused=[]
    for isolate,attempt in pilot_folders.items():
        original=json.loads((attempt.parent/'complete.json').read_text())
        if original['input_sha256']!=sources[isolate]['sha256']:
            raise RuntimeError('Pilot genome changed: '+isolate)
        key=fingerprint(dict(input=sources[isolate]['sha256'],config=cfg,databases=db,
            tools=env['tools'],code=implementation))
        folder=OUT/'isolates'/isolate/key;folder.mkdir(parents=True,exist_ok=True)
        doc=dict(original,reused_from=str(attempt.parent/'complete.json'),
            reuse_scope='identical genome, annotation tools, databases and settings; output location differs')
        if not (folder/'complete.json').exists():save_json(folder/'complete.json',doc)
        reused.append(isolate)
    save_json(OUT/'pilot_annotation_reuse.json',dict(isolates=reused,database_checksums=db))
    status('annotation','running',total=1667,reused=len(reused))
    annotate(cfg,OUT,limit=0)
    status('annotation','success',total=1667)
    map_full(cfg)


def map_full(cfg):
    status('protein_mapping','running')
    folders=successful_folders(OUT)
    if len(folders)!=1667:raise RuntimeError('Full annotation incomplete')
    files,reference_ids=validate_string(cfg)
    work=OUT/'context';work.mkdir(exist_ok=True)
    ids=sorted(reference_ids)
    # Fixed reference nodes/edges from the completed pilot, not cohort selection.
    for name in ['nodes.tsv','edges.tsv']:
        destination=work/name
        if destination.exists() and digest(destination)!=digest(CONTEXT/name):
            raise RuntimeError('Reference topology differs from pilot')
        if not destination.exists():shutil.copyfile(CONTEXT/name,destination)
    ref=work/'reference.faa'
    ref.write_text(''.join('>'+k+'\n'+v+'\n' for k,v in fasta(files['sequences'])))
    if not (work/'reference.dmnd').exists():
        command([cfg['tools']['diamond'],'makedb','--in',ref,'--db',work/'reference'],work/'diamond.log',cfg['timeout_seconds'])
    connection=sqlite3.connect(work/'sequence_mapping.sqlite')
    connection.execute('CREATE TABLE IF NOT EXISTS mapping (query_id TEXT PRIMARY KEY, targets TEXT NOT NULL)')
    signature=fingerprint(dict(reference=digest(ref),diamond=__import__('subprocess').check_output(
        [cfg['tools']['diamond'],'version'],text=True),thresholds=[90,90,90],script=digest(__file__)))
    save_json(work/'mapping_settings.json',dict(signature=signature,thresholds=[90,90,90],
        reference_sha256=digest(ref)),immutable=True)
    # Warm exact sequence cache with the verified whole-proteome pilot alignments.
    pilot_targets=collections.defaultdict(dict)
    for row in read_table(CONTEXT/'protein_string_mapping.tsv'):
        if row['string_id']:
            pilot_targets[row['query_id']][row['string_id']]={k:row[k] for k in
                ['identity','query_coverage','target_coverage']}
        else:pilot_targets[row['query_id']]
    connection.executemany('INSERT OR IGNORE INTO mapping VALUES (?,?)',
        ((q,json.dumps(t)) for q,t in pilot_targets.items()));connection.commit()
    from hashlib import sha256
    for number,(isolate,folder) in enumerate(sorted(folders.items()),1):
        result_dir=work/'isolates'/isolate;result_dir.mkdir(parents=True,exist_ok=True)
        marker=result_dir/'complete.json'
        faa=folder/'annotation/annotation.faa'
        if marker.exists():
            previous=json.loads(marker.read_text())
            if previous['faa_sha256']!=digest(faa) or previous['mapping_signature']!=signature:
                raise RuntimeError('Mapped annotation/settings changed: '+isolate)
            verify_checksums(previous['outputs'],'isolate context')
            continue
        records=list(fasta(faa));query_ids={};novel={}
        for protein,seq in records:
            seq=seq.rstrip('*');q='seq_'+sha256(seq.encode()).hexdigest();query_ids[protein]=q
            if connection.execute('SELECT 1 FROM mapping WHERE query_id=?',(q,)).fetchone() is None:
                novel[q]=seq
        if novel:
            query=result_dir/'queries.faa';hits=result_dir/'hits.tsv'
            query.write_text(''.join('>'+q+'\n'+seq+'\n' for q,seq in sorted(novel.items())))
            command([cfg['tools']['diamond'],'blastp','--query',query,'--db',work/'reference',
                '--out',hits,'--threads',str(cfg['threads']),'--sensitive','--block-size','0.25',
                '--max-target-seqs','0','--max-hsps','1','--outfmt','6','qseqid','sseqid','pident',
                'qstart','qend','qlen','sstart','send','slen','bitscore','evalue'],result_dir/'diamond.log',cfg['timeout_seconds'])
            passing=collections.defaultdict(dict)
            with hits.open() as stream:
                for line in stream:
                    q,t,identity,qs,qe,ql,ss,se,sl,score,ev=line.rstrip().split('\t')
                    qc=100*(abs(int(qe)-int(qs))+1)/int(ql);tc=100*(abs(int(se)-int(ss))+1)/int(sl)
                    if t not in reference_ids or q not in novel:raise RuntimeError('Unexpected alignment identifiers')
                    if float(identity)>=90 and qc>=90 and tc>=90:
                        passing[q][t]=dict(identity=float(identity),query_coverage=qc,target_coverage=tc)
            connection.executemany('INSERT INTO mapping VALUES (?,?)',
                ((q,json.dumps(passing[q])) for q in novel));connection.commit()
        certain,uncertain=set(),set();counts=collections.Counter();mapping=[]
        for protein,q in query_ids.items():
            targets=json.loads(connection.execute('SELECT targets FROM mapping WHERE query_id=?',(q,)).fetchone()[0])
            state='clear' if len(targets)==1 else 'ambiguous' if targets else 'unmapped';counts[state]+=1
            if state=='clear':certain.update(targets)
            elif state=='ambiguous':uncertain.update(targets)
            for target in sorted(targets) if targets else ['']:
                mapping.append(dict(local_protein_id=protein,query_id=q,string_id=target,status=state,
                    **(targets.get(target) or dict(identity='',query_coverage='',target_coverage=''))))
        write_table(result_dir/'protein_mapping.tsv',mapping,list(mapping[0]))
        save_json(result_dir/'presence.json',dict(isolate_id=isolate,present=sorted(certain),
            ambiguous=sorted(uncertain-certain),protein_counts=dict(counts)))
        save_json(marker,dict(faa_sha256=digest(faa),mapping_signature=signature,
            outputs={str(result_dir/n):digest(result_dir/n) for n in ['protein_mapping.tsv','presence.json']}))
        if number%10==0 or number==len(folders):status('protein_mapping','running',completed=number,total=len(folders))
    connection.close()
    order=read_table(OUT/'isolate_order.tsv')
    def presence_rows():
        for row in order:
            isolate=row['isolate_id'];doc=json.loads((work/'isolates'/isolate/'presence.json').read_text())
            present=set(doc['present']);ambiguous=set(doc['ambiguous'])
            yield dict(isolate_id=isolate,**{gene:'NA' if gene in ambiguous else int(gene in present) for gene in ids})
    write_table(work/'gene_presence.tsv',presence_rows(),['isolate_id',*ids])
    # Preserve AMR/virulence evidence separately, retaining the pilot train-only vocabulary.
    vocabulary=list(read_table(PILOT/'node_order.tsv'))
    genes=[r['canonical_gene_id'] for r in vocabulary]
    def amr_rows():
        for row in order:
            isolate=row['isolate_id'];calls=read_table(folders[isolate]/'gene_calls.tsv')
            found={c['canonical_gene_id'] for c in calls if c['call_type']=='gene'
                and c['status']=='detected_integrity_unverified' and c['category'] in ['AMR','VIRULENCE']}
            yield dict(isolate_id=isolate,**{g:int(g in found) for g in genes})
    write_table(work/'amr_virulence_presence_pilot_vocabulary.tsv',amr_rows(),['isolate_id',*genes])
    save_json(work/'complete.json',dict(isolates=len(folders),nodes=len(ids),
        outputs={str(work/n):digest(work/n) for n in ['nodes.tsv','edges.tsv','gene_presence.tsv','amr_virulence_presence_pilot_vocabulary.tsv']},
        note='Pilot AMR vocabulary retained; full gene_calls preserve additional AMR/virulence calls for later train-only vocabulary review. No phenotype training.'))
    status('complete','success',isolates=len(folders),nodes=len(ids))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('pipeline','error',error=str(exc))
        raise
