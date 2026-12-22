"""Retrieve published cohort metadata; resolve exact accessions before bulk reads."""
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/paper_public'
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {
    'Supplementary_Data_1.xlsx': 'https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-026-69934-8/MediaObjects/41467_2026_69934_MOESM4_ESM.xlsx',
    'supplementary_information.pdf': 'https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-026-69934-8/MediaObjects/41467_2026_69934_MOESM1_ESM.pdf',
    'repository_tree.json': 'https://api.github.com/repos/andyvng/amr-gnn/git/trees/main?recursive=1',
    'zenodo_record.json': 'https://zenodo.org/api/records/18500983',
}


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'AMRGNN-public-data-retrieval/1.0'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read()


def save_source(item):
    name, url = item
    path = OUT / name
    try:
        data = path.read_bytes() if path.exists() else fetch(url)
        path.write_bytes(data)
        return dict(file=name, url=url, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), status='available')
    except Exception as error:
        return dict(file=name, url=url, status='failed', error=str(error))


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        source_log = list(pool.map(save_source, SOURCES.items()))
    (OUT / 'sources.json').write_text(json.dumps(source_log, indent=2))
    print(json.dumps(source_log, indent=2), flush=True)
    workbook_path = OUT / 'Supplementary_Data_1.xlsx'
    if not workbook_path.exists():
        raise RuntimeError('Published workbook unavailable; do not substitute an unverified cohort')
    sheet = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True).active
    rows = list(sheet.values)
    antibiotics = [(i, rows[0][i]) for i in range(4, len(rows[0]), 2)]
    cohort, phenotypes = [], []
    for row in rows[2:]:
        if not row[0]:
            continue
        accession = str(row[0]).strip()
        cohort.append(dict(accession=accession, study_id=row[1], study=row[2], sequence_type=row[3]))
        for i, antibiotic in antibiotics:
            if row[i] is not None or row[i+1] is not None:
                phenotypes.append(dict(accession=accession, antibiotic=antibiotic, mic=row[i], phenotype=row[i+1]))
    write_csv(OUT/'paeruginosa_cohort.csv', cohort, ['accession','study_id','study','sequence_type'])
    write_csv(OUT/'paeruginosa_phenotypes.csv', phenotypes, ['accession','antibiotic','mic','phenotype'])
    projects = ['PRJNA1220180','PRJEB21341','PRJEB31047','PRJEB37711','PRJEB40140','PRJEB61879','PRJNA264310','PRJNA288601','PRJNA526797','PRJNA656645']
    fields = 'run_accession,study_accession,sample_accession,experiment_accession,fastq_ftp,fastq_bytes,fastq_md5'
    requests = []
    for project in projects:
        url = 'https://www.ebi.ac.uk/ena/portal/api/filereport?' + urllib.parse.urlencode(dict(accession=project,result='read_run',fields=fields,format='tsv'))
        requests.append((f'{project}_ena.tsv', url))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(save_source, requests):
            source_log.append(result)
            print(json.dumps(result), flush=True)
    (OUT/'sources.json').write_text(json.dumps(source_log, indent=2))
    runs = {}
    for file in OUT.glob('*_ena.tsv'):
        for row in csv.DictReader(io.StringIO(file.read_text()), delimiter='\t'):
            runs[row['run_accession']] = row
    matched, unresolved = [], []
    for row in cohort:
        hits = [r for r in runs.values() if row['accession'] in [r['run_accession'],r['sample_accession'],r['experiment_accession']]]
        if hits:
            matched.extend(dict(cohort_accession=row['accession'], **r) for r in hits)
        else:
            unresolved.append(row)
    write_csv(OUT/'paeruginosa_read_manifest.csv', matched, ['cohort_accession']+fields.split(','))
    write_csv(OUT/'paeruginosa_unresolved.csv', unresolved, ['accession','study_id','study','sequence_type'])
    unique_runs = {r['run_accession']:r for r in matched}
    summary = dict(cohort_isolates=len(cohort), phenotype_records=len(phenotypes), antibiotics=len(antibiotics),
                   matched_isolates=len(cohort)-len(unresolved), unresolved_isolates=len(unresolved),
                   matched_runs=len(unique_runs), compressed_fastq_bytes=sum(int(n) for r in unique_runs.values() for n in r['fastq_bytes'].split(';') if n),
                   raw_reads_downloaded=False)
    (OUT/'retrieval_status.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
