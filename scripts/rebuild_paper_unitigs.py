"""Rebuild full cohort unitigs for paper-style Pyseer selection."""
import csv
import json
import subprocess
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/paper_unitig_rebuild'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'build_complete.json').unlink(missing_ok=True)
    staging=OUT/'genomes';staging.mkdir(exist_ok=True)
    status=list(csv.DictReader((ROOT/'experiments/gene_string_full/processing_status.tsv').open(),delimiter='\t'))
    source=json.loads((ROOT/'experiments/gene_string_full/source_manifest.json').read_text())
    manifest=[];refs=[]
    for row in status:
        ident=row['isolate_id'];folder=row['folder'].replace('\\','/')
        if folder.startswith('/work/'):folder=folder[6:]
        candidates=list((ROOT/folder).rglob('*.fna'))
        assert len(candidates)==1,(ident,candidates)
        path=candidates[0];bases=0;contigs=0
        with path.open() as f:
            for line in f:
                if line.startswith('>'):contigs+=1
                else:bases+=len(line.strip())
        assert bases==source[ident]['bases']
        assert contigs==source[ident]['contigs']
        staged=staging/(ident+'.fna')
        if not staged.exists():os.link(path,staged)
        refs.append('/workspace/'+staged.relative_to(ROOT).as_posix())
        manifest.append(dict(isolate_id=ident,path=str(path.relative_to(ROOT)),bases=bases,contigs=contigs))
        if len(manifest)%100==0:print('VALIDATED',len(manifest),'of',len(status),'genomes',flush=True)
    assert len(refs)==1667 and len(set(r['isolate_id'] for r in manifest))==1667
    (OUT/'genomes.txt').write_bytes(('\n'.join(refs)+'\n').encode())
    (OUT/'sources.json').write_text(json.dumps(manifest,indent=2))
    print('Validated retained FASTA base/contig counts for all 1667 isolates',flush=True)
    command=['docker','run','--rm','--name','amr-paper-unitigs','-v',str(ROOT)+':/workspace','pyseer_image','micromamba','run','-n','base',
        'unitig-caller','--call','--refs','/workspace/experiments/paper_unitig_rebuild/genomes.txt','--pyseer','--write-graph',
        '--out','/workspace/experiments/paper_unitig_rebuild/cohort','--threads','4']
    (OUT/'command.json').write_text(json.dumps(command,indent=2))
    subprocess.run(command,cwd=ROOT,check=True)
    assert (OUT/'cohort.pyseer').stat().st_size>1000,'Empty unitig output; build failed despite tool exit status'
    with (OUT/'cohort.pyseer').open() as stream:
        first=next(stream)
        assert '|' in first and ':1' in first,'Invalid unitig calls'
    (OUT/'build_complete.json').write_text(json.dumps(dict(status='complete')))

if __name__=='__main__':main()
