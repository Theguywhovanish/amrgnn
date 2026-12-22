"""Restore/check AMRFinder image then annotate with species catalogue, resumably."""
import csv
import json
import subprocess
import time
from pathlib import Path
from train_string_rs_exploratory import ROOT,save,sha

OUT=ROOT/'experiments/species_mutation_annotation'
IMAGE='amrgnn-amrfinder:3.12.8'
DB=ROOT/'data/protein_databases/amrfinder/2024-07-22.1'

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic()
    for _ in range(120):
        found=subprocess.run(['docker','image','inspect',IMAGE],capture_output=True)
        if found.returncode==0:break
        save(OUT/'progress.json',dict(status='waiting_for_image_build',seconds=time.monotonic()-start))
        time.sleep(15)
    else:raise RuntimeError('AMRFinder image build not ready after30min; inspect build logs')
    def mount(p):return '/workspace/'+p.relative_to(ROOT).as_posix()
    prefix=['docker','run','--rm','--memory','3g','-v',str(ROOT)+':/workspace',IMAGE,'micromamba','run','-n','base','amrfinder']
    check=subprocess.run(prefix+['--database',mount(DB),'--list_organisms'],capture_output=True,text=True,check=True)
    (OUT/'organisms.txt').write_text(check.stdout+check.stderr)
    assert 'Klebsiella_pneumoniae' in check.stdout+check.stderr
    save(OUT/'manifest.json',dict(image=IMAGE,amrfinder='3.12.8',database='2024-07-22.1',organism='Klebsiella_pneumoniae',
        mutation_catalogue_sha256=sha(DB/'AMRProt-mutation.tab'),note='New annotation outputs; prior results untouched. Absence of calls is not wild-type proof.'))
    status=list(csv.DictReader((ROOT/'experiments/gene_string_full/processing_status.tsv').open(),delimiter='\t'))
    mutation_rows=[]
    for number,entry in enumerate(status,1):
        folder=ROOT/entry['folder'].replace('\\','/').removeprefix('/work/')
        out=OUT/entry['isolate_id'];out.mkdir(exist_ok=True)
        if not(out/'complete.json').exists():
            paths={extension:list(folder.rglob('*.'+extension)) for extension in ['fna','faa','gff']}
            assert all(len(v)==1 for v in paths.values()),entry['isolate_id']
            command=prefix+['-n',mount(paths['fna'][0]),'-p',mount(paths['faa'][0]),'-g',mount(paths['gff'][0]),
                '--annotation_format','prokka','--plus','--organism','Klebsiella_pneumoniae','--threads','2','--database',mount(DB),
                '--ident_min','-1','--coverage_min','.9','--output',mount(out/'amrfinder.tsv')]
            save(out/'command.json',command)
            with (out/'run.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            save(out/'complete.json',dict(status='complete',output_sha256=sha(out/'amrfinder.tsv')))
        with (out/'amrfinder.tsv').open() as f:
            for row in csv.DictReader(f,delimiter='\t'):
                if row.get('Element subtype')=='POINT' or row.get('Method')=='POINT':
                    mutation_rows.append(dict(isolate_id=entry['isolate_id'],**row))
        save(OUT/'progress.json',dict(status='annotating',completed=number,total=len(status),mutation_calls=len(mutation_rows),seconds=time.monotonic()-start))
        print('ANNOTATED',number,entry['isolate_id'],'mutation_calls',len(mutation_rows),flush=True)
        if mutation_rows:
            with (OUT/'mutation_calls.tsv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(mutation_rows[0]),delimiter='\t');writer.writeheader();writer.writerows(mutation_rows)
    save(OUT/'complete.json',dict(status='complete',isolates=len(status),mutation_calls=len(mutation_rows),seconds=time.monotonic()-start))

if __name__=='__main__':main()
