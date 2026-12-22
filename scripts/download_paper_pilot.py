"""Select a reproducible, study-balanced assembly pilot from the published cohort."""
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/paper_public'
OUT = SOURCE / 'pilot_300'


def read(name):
    with (SOURCE / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def download(row):
    destination = OUT / 'assemblies' / (row['accession'] + '.fna.gz')
    url = row['assembly_url']
    try:
        with urllib.request.urlopen(row['checksum_url'], timeout=60) as response:
            checks = response.read().decode()
        filename = url.rsplit('/', 1)[-1]
        expected = next(line.split()[0] for line in checks.splitlines()
                        if line.split()[-1].removeprefix('./') == filename)
        if destination.exists():
            digest = hashlib.md5(destination.read_bytes()).hexdigest()
        else:
            digest = None
        if digest != expected:
            partial = destination.with_suffix('.part')
            with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as handle:
                shutil.copyfileobj(response, handle)
            digest = hashlib.md5(partial.read_bytes()).hexdigest()
            if digest != expected:
                raise ValueError('NCBI checksum mismatch')
            partial.replace(destination)
        bases = contigs = 0
        with gzip.open(destination, 'rt') as f:
            for line in f:
                if line.startswith('>'):
                    contigs += 1
                else:
                    bases += len(line.strip())
        if not contigs or not bases:
            raise ValueError('Empty or invalid FASTA')
        return dict(accession=row['accession'], status='verified', bytes=destination.stat().st_size,
                    md5=digest, bases=bases, contigs=contigs, error='')
    except Exception as error:
        return dict(accession=row['accession'], status='failed', bytes=0, md5='', bases=0,
                    contigs=0, error=str(error))


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'assemblies').mkdir(exist_ok=True)
    with (SOURCE / 'paeruginosa_assembly_summary.txt').open() as f:
        next(f)
        headers = next(f).lstrip('# ').rstrip().split('\t')
        assemblies = list(csv.DictReader(f, fieldnames=headers, delimiter='\t'))
    samples, strains = collections.defaultdict(list), collections.defaultdict(list)
    for a in assemblies:
        if a['ftp_path'] == 'na' or a['version_status'] != 'latest':
            continue
        samples[a['biosample']].append(a)
        if a['bioproject'] == 'PRJNA264310':
            strains[a['infraspecific_name'].removeprefix('strain=')].append(a)
    runs = {r['cohort_accession']: r for r in read('paeruginosa_read_manifest.csv')}
    candidates = []
    for c in read('paeruginosa_cohort.csv'):
        run = runs.get(c['accession'])
        hits = samples.get(run['sample_accession'], []) if run else strains.get(c['accession'], [])
        if not hits:
            continue
        # Prefer full assemblies, then more contiguous assemblies, with a stable tie-breaker.
        rank = {'Complete Genome': 0, 'Chromosome': 1, 'Scaffold': 2, 'Contig': 3}
        a = sorted(hits, key=lambda a: (a['genome_rep'] != 'Full', rank.get(a['assembly_level'], 4), a['assembly_accession']))[0]
        base = a['ftp_path'].rstrip('/')
        candidates.append(dict(**c, assembly_accession=a['assembly_accession'], biosample=a['biosample'],
                               match_method='run_to_biosample' if run else 'exact_strain_and_bioproject',
                               assembly_level=a['assembly_level'],
                               assembly_url=base+'/'+base.rsplit('/',1)[-1]+'_genomic.fna.gz',
                               checksum_url=base+'/md5checksums.txt'))
    groups = collections.defaultdict(list)
    for c in candidates:
        groups[c['study']].append(c)
    rng = random.Random(222)
    for name in sorted(groups):
        groups[name].sort(key=lambda r:r['accession'])
        rng.shuffle(groups[name])
    selected = []
    while len(selected) < 300 and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(selected) < 300:
                selected.append(groups[name].pop())
    assert len(selected) == 300
    assert len({r['assembly_accession'] for r in selected}) == 300
    write('assembly_manifest.csv', selected)
    ids = {r['accession'] for r in selected}
    phenotypes = [r for r in read('paeruginosa_phenotypes.csv') if r['accession'] in ids]
    write('phenotypes.csv', phenotypes)
    counts = collections.defaultdict(collections.Counter)
    for r in phenotypes:
        counts[r['antibiotic']][r['phenotype']] += 1
    summary = dict(selection='Seed 222, round-robin across studies with available assemblies; no outcome-based selection.',
                   matching_candidates=len(candidates), selected_isolates=len(selected),
                   studies=dict(collections.Counter(r['study'] for r in selected)),
                   labels={k:dict(v) for k,v in counts.items()},
                   caveats=['Public assemblies may differ from the paper assembly workflow.',
                            'Study-balanced pilot is not representative of full cohort prevalence.',
                            'No train/test split or feature selection performed yet.'])
    (OUT/'selection.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(download, selected):
            results.append(result)
            write('download_status.csv', results)
            if len(results) % 20 == 0:
                print(f'Processed {len(results)}/300; verified {sum(r["status"]=="verified" for r in results)}', flush=True)
    summary['verified_downloads'] = sum(r['status']=='verified' for r in results)
    summary['compressed_bytes'] = sum(r['bytes'] for r in results)
    summary['uncompressed_sequence_bases'] = sum(r['bases'] for r in results)
    (OUT/'selection.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
