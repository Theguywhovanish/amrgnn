"""Merge bounded queries into a packed presence matrix and Pyseer input."""
import json
import math
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/paper_unitig_rebuild'
SOURCE=BASE/'low_memory'
OUT=BASE/'merged'

def main():
    OUT.mkdir(exist_ok=True);started=time.monotonic()
    assert json.loads((SOURCE/'query_complete.json').read_text())['genomes']==1667
    ids=[Path(p).stem for p in (BASE/'genomes.txt').read_text().splitlines()]
    assert len(set(ids))==1667
    lookup={s:i for i,s in enumerate(ids)}
    sequences=(SOURCE/'unitigs.txt').read_text().splitlines()
    index={s:i for i,s in enumerate(sequences)}
    assert len(index)==len(sequences),'Duplicate graph sequences require explicit consolidation'
    shape=(len(sequences),math.ceil(len(ids)/8))
    packed=np.memmap(OUT/'presence.bits',dtype=np.uint8,mode='w+',shape=shape);packed[:]=0
    print('Merging',len(sequences),'unitigs across',len(ids),'isolates',flush=True)
    for number in range(84):
        prefix=SOURCE/f'batch_{number:03d}'
        receipt=json.loads(prefix.with_suffix('.complete.json').read_text())
        batchids=[Path(p).stem for p in receipt['genomes']]
        local={s:i for i,s in enumerate(batchids)}
        masks=np.zeros(len(sequences),dtype=np.uint32)
        seen=0
        with prefix.with_suffix('.pyseer').open() as stream:
            for line in stream:
                seq,sep,calls=line.partition('|');assert sep
                row=index[seq.strip().lower()];mask=0
                for call in calls.split():
                    ident,value=call.rsplit(':',1);assert value=='1' and ident in local
                    mask |= 1<<local[ident]
                assert masks[row]==0,'Duplicate row in query batch'
                masks[row]=mask;seen+=1
        for j,ident in enumerate(batchids):
            col=lookup[ident]
            packed[:,col//8] |= (((masks>>j)&1).astype(np.uint8) << (col%8))
        packed.flush()
        (OUT/'progress.json').write_text(json.dumps(dict(stage='merge',completed_batches=number+1,total_batches=84,seconds=time.monotonic()-started)))
        print('MERGED',number+1,'rows',seen,flush=True)
    counts=np.zeros(len(sequences),dtype=np.uint16)
    pop=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    for col in range(shape[1]):counts+=pop[packed[:,col]]
    selected=np.flatnonzero((counts>=math.ceil(.05*len(ids)))&(counts<=math.floor(.95*len(ids))))
    np.save(OUT/'prevalence_counts.npy',counts);np.save(OUT/'prevalence_selected_rows.npy',selected)
    print('PREVALENCE FILTER retained',len(selected),flush=True)
    # Save full packed matrix so fold-specific prevalence filtering remains possible.
    (OUT/'matrix.json').write_text(json.dumps(dict(shape=shape,isolates=ids,bit_order='little',unitigs_file=str(SOURCE/'unitigs.txt'),
        prevalence_note='Global 5-95% export mirrors paper preprocessing; full matrix retained for training-only filtering.')))
    with (OUT/'unitigs_5_95.pyseer').open('w',newline='\n') as target:
        for row in selected:
            present=np.flatnonzero(np.unpackbits(packed[row],bitorder='little')[:len(ids)])
            target.write(sequences[row]+' | '+' '.join(ids[i]+':1' for i in present)+'\n')
    (OUT/'complete.json').write_text(json.dumps(dict(status='complete',unitigs=len(sequences),filtered_unitigs=len(selected),isolates=len(ids),seconds=time.monotonic()-started)))
    print('MERGE COMPLETE',flush=True)

if __name__=='__main__':main()
