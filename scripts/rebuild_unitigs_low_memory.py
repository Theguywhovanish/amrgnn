"""Query saved graph segments in bounded genome batches; preserve calls for merging."""
import json
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/paper_unitig_rebuild'
OUT=BASE/'low_memory'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic()
    graph=BASE/'genomes.gfa';unitigs=OUT/'unitigs.txt'
    if not (OUT/'unitigs_complete.json').exists():
        count=0
        with graph.open() as source,unitigs.open('w',newline='\n') as target:
            for line in source:
                if line.startswith('S\t'):
                    seq=line.split('\t',3)[2]
                    assert seq!='*' and len(seq)>=31
                    target.write(seq.lower()+'\n');count+=1
        assert count>862
        (OUT/'unitigs_complete.json').write_text(json.dumps(dict(unitigs=count,source=str(graph))))
    refs=(BASE/'genomes.txt').read_text().splitlines()
    assert len(refs)==1667 and len(set(refs))==1667
    batches=[refs[i:i+20] for i in range(0,len(refs),20)]
    print('Graph unitigs',json.loads((OUT/'unitigs_complete.json').read_text())['unitigs'],'genome batches',len(batches),flush=True)
    for number,part in enumerate(batches):
        prefix=OUT/f'batch_{number:03d}'
        receipt=prefix.with_suffix('.complete.json')
        if receipt.exists():continue
        listing=prefix.with_suffix('.refs.txt');listing.write_bytes(('\n'.join(part)+'\n').encode())
        def container(path):return '/workspace/'+path.relative_to(ROOT).as_posix()
        command=['docker','run','--rm','--name','amr-unitigs-low-memory','--memory','3g','--memory-swap','6g','-v',str(ROOT)+':/workspace',
            'pyseer_image','micromamba','run','-n','base','unitig-caller','--simple','--refs',container(listing),
            '--unitigs',container(unitigs),'--pyseer','--no-save-idx','--out',container(prefix),'--threads','1']
        (OUT/'progress.json').write_text(json.dumps(dict(status='running',batch=number+1,total=len(batches),completed_genomes=number*20,seconds=time.monotonic()-start)))
        print('START batch',number+1,'of',len(batches),'genomes',len(part),flush=True)
        with prefix.with_suffix('.stdout.log').open('w') as stdout,prefix.with_suffix('.stderr.log').open('w') as stderr:
            subprocess.run(command,stdout=stdout,stderr=stderr,check=True)
        calls=prefix.with_suffix('.pyseer')
        assert calls.exists() and calls.stat().st_size>0
        with calls.open() as stream:
            first=next(stream);assert '|' in first
        receipt.write_text(json.dumps(dict(status='complete',genomes=part,bytes=calls.stat().st_size)))
        print('COMPLETE batch',number+1,flush=True)
    (OUT/'query_complete.json').write_text(json.dumps(dict(status='complete',batches=len(batches),genomes=len(refs),seconds=time.monotonic()-start)))
    print('ALL BATCH QUERIES COMPLETE; merge and prevalence filtering required before Pyseer',flush=True)

if __name__=='__main__':main()
