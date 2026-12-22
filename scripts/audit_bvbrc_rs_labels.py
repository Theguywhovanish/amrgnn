"""Read-only BV-BRC/PATRIC laboratory R/S audit for the existing KPN cohort.

Writes a separate provenance-bearing snapshot and candidate labels. Existing
training labels, model outputs and slide files are never modified.
"""
import collections
import concurrent.futures
import csv
import datetime
import decimal
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/bvbrc_rs_audit_2026-10-28'
DRUGS = ['Ceftriaxone', 'Ciprofloxacin', 'Gentamicin', 'Meropenem', 'Tetracycline', 'Tobramycin', 'Levofloxacin', 'Imipenem']
BASE = 'https://www.bv-brc.org/api/genome_amr/'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_table(path, rows, fields, delimiter='\t'):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def normalized_mic(value):
    value = str(value).strip().replace('≤', '<=').replace('≥', '>=').replace(' ', '')
    match = re.fullmatch(r'(<=|>=|<|>|=)?([0-9]+(?:\.[0-9]+)?)', value)
    if not match:
        return value
    return (match[1] or '=') + str(decimal.Decimal(match[2]).normalize())


def lab_record(row):
    # Do not treat genotype predictions as laboratory ground truth.
    return row.get('evidence', '').strip().casefold() == 'laboratory method' and not row.get('computational_method')


def fetch_batch(number, ids):
    folder = OUT / 'raw'
    data_path = folder / f'batch_{number:02d}.json'
    metadata_path = folder / f'batch_{number:02d}.metadata.json'
    if data_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        assert metadata['genome_ids'] == ids and metadata['antibiotics'] == DRUGS
        assert sha(data_path) == metadata['sha256']
        return json.loads(data_path.read_text()), metadata
    all_rows, requests, offset = [], [], 0
    while True:
        query = 'and(in(genome_id,(' + ','.join(ids) + ')),in(antibiotic,(' + ','.join(d.lower() for d in DRUGS) + ')))&sort(id)&limit(5000,' + str(offset) + ')'
        url = BASE + '?' + urllib.parse.quote(query, safe='(),&=')
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={'Accept': 'application/json', 'User-Agent': 'AMR-research-label-audit/1.0'})
                with urllib.request.urlopen(request, timeout=45) as response:
                    raw = response.read()
                    headers = dict(response.headers)
                    content_range = response.headers.get('Content-Range', '')
                    rows = json.loads(raw)
                if not isinstance(rows, list):
                    raise RuntimeError('Non-array API response')
                assert all(r.get('genome_id') in ids for r in rows), 'Unexpected genome ID'
                assert all(r.get('antibiotic', '').casefold() in {d.lower() for d in DRUGS} for r in rows), 'Unexpected antibiotic'
                requests.append(dict(url=url, retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    headers=headers, records=len(rows), response_body_sha256=hashlib.sha256(raw).hexdigest()))
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        all_rows.extend(rows)
        match = re.search(r'/(\d+)', content_range)
        total = int(match[1]) if match else None
        offset += len(rows)
        if total is not None and offset >= total:
            break
        if not rows or (total is None and len(rows) < 5000):
            break
    keys = [r['id'] for r in all_rows]
    assert len(keys) == len(set(keys)), 'Repeated API records within a batch'
    save(data_path, all_rows)
    metadata = dict(genome_ids=ids, antibiotics=DRUGS, requests=requests, records=len(all_rows), sha256=sha(data_path))
    save(metadata_path, metadata)
    print('Downloaded batch', number, 'genomes', len(ids), 'records', len(all_rows), flush=True)
    return all_rows, metadata


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'raw').mkdir(exist_ok=True)
    (OUT / 'candidate_labels').mkdir(exist_ok=True)
    cohort_path = ROOT / 'experiments/gene_string_full/source_manifest.json'
    cohort = sorted(json.loads(cohort_path.read_text()))
    assert len(cohort) == 1667
    manifest = dict(purpose='Laboratory phenotype availability and label audit; no model training',
        cohort_source=str(cohort_path.relative_to(ROOT)), cohort_source_sha256=sha(cohort_path), genomes=len(cohort),
        source_api=BASE, antibiotics=DRUGS, script_sha256=sha(Path(__file__)),
        acceptance='Evidence explicitly Laboratory Method, no computational_method, unanimous reported Resistant or Susceptible phenotype for each genome/drug',
        exclusions='Intermediate, non-susceptible, missing phenotype, mixed laboratory phenotypes, computational-only and other evidence remain distinct; no MIC breakpoint inference')
    save(OUT / 'manifest.json', manifest)
    batches = [(i // 100, cohort[i:i + 100]) for i in range(0, len(cohort), 100)]
    rows, batch_metadata = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fetch_batch, i, ids) for i, ids in batches]
        for future in concurrent.futures.as_completed(futures):
            result, metadata = future.result()
            rows.extend(result)
            batch_metadata.append(metadata)
    assert len({r['id'] for r in rows}) == len(rows)
    by_pair = collections.defaultdict(list)
    for row in rows:
        by_pair[(row['genome_id'], row['antibiotic'].casefold())].append(row)
    local_map_path = ROOT / 'Dataset/Dataset/data_map.csv'
    with local_map_path.open(encoding='utf-8-sig', newline='') as f:
        local_map = list(csv.DictReader(f))
    local_mics = collections.defaultdict(set)
    for row in local_map:
        local_mics[(row['PATRIC ID'], row['Antibiotic'].casefold())].add(normalized_mic(row['Actual MIC']))
    evidence_counts = collections.Counter(r.get('evidence', '(missing)') for r in rows)
    all_status, provenance, comparison_rows, disagreements, coverage = [], [], [], [], []
    for drug in DRUGS:
        local_path = ROOT / 'data' / ('labels.csv' if drug == 'Ceftriaxone' else f'labels_{drug}.csv')
        with local_path.open(encoding='utf-8-sig', newline='') as f:
            old = {r['id']: int(r[drug]) for r in csv.DictReader(f)}
        statuses, candidates = [], []
        for ident in cohort:
            records = by_pair[(ident, drug.lower())]
            laboratory = [r for r in records if lab_record(r)]
            computational = [r for r in records if r.get('evidence', '').casefold() == 'computational method' or r.get('computational_method')]
            phenotypes = sorted({r['resistant_phenotype'].strip() for r in laboratory if r.get('resistant_phenotype', '').strip()})
            phenotype = phenotypes[0] if len(phenotypes) == 1 else ''
            status = ('missing_lab_record' if not laboratory else 'missing_lab_phenotype' if not phenotypes else
                'conflicting_lab_phenotypes' if len(phenotypes) > 1 else 'accepted_binary' if phenotype in ['Resistant', 'Susceptible'] else 'intermediate' if phenotype == 'Intermediate' else 'other_nonbinary')
            matches = [r for r in laboratory if normalized_mic(r.get('measurement', '')) in local_mics[(ident, drug.lower())]]
            units = sorted({r['measurement_unit'] for r in laboratory if r.get('measurement_unit')})
            methods = sorted({r['laboratory_typing_method'] for r in laboratory if r.get('laboratory_typing_method')})
            standards = sorted({str(r.get('testing_standard', '')) + ' ' + str(r.get('testing_standard_year', '')) for r in laboratory})
            pmids = sorted({str(p) for r in laboratory for p in r.get('pmid', [])})
            item = dict(id=ident, antibiotic=drug, status=status, laboratory_phenotypes=';'.join(phenotypes),
                laboratory_records=len(laboratory), computational_records=len(computational),
                laboratory_measurements=';'.join(sorted({r.get('measurement', '') for r in laboratory})),
                measurement_units=';'.join(units), laboratory_methods=';'.join(methods), standards=';'.join(standards),
                pmids=';'.join(pmids), record_ids=';'.join(sorted(r['id'] for r in laboratory)),
                actual_mic_matches_database=bool(matches), in_current_label_file=ident in old)
            statuses.append(item)
            all_status.append(item)
            if status == 'accepted_binary':
                label = int(phenotype == 'Resistant')
                candidates.append(dict(id=ident, **{drug: label}))
                provenance.append(dict(**item, binary_label=label))
                if ident in old:
                    c = dict(id=ident, antibiotic=drug, current_derived_label=old[ident], laboratory_label=label,
                        agreement=old[ident] == label, laboratory_measurement=item['laboratory_measurements'],
                        units=item['measurement_units'], standard=item['standards'], pmids=item['pmids'])
                    comparison_rows.append(c)
                    if not c['agreement']:
                        disagreements.append(c)
        write_table(OUT / 'candidate_labels' / f'labels_{drug}_bvbrc_laboratory.csv', candidates, ['id', drug], delimiter=',')
        comparable = [r for r in comparison_rows if r['antibiotic'] == drug]
        counts = collections.Counter(r['status'] for r in statuses)
        summary = dict(antibiotic=drug, cohort_n=len(cohort), laboratory_record_isolates=sum(r['laboratory_records'] > 0 for r in statuses),
            usable_binary=len(candidates), susceptible=sum(r[drug] == 0 for r in candidates), resistant=sum(r[drug] == 1 for r in candidates),
            intermediate=counts['intermediate'], conflicting=counts['conflicting_lab_phenotypes'],
            other_nonbinary=counts['other_nonbinary'], missing_lab_record=counts['missing_lab_record'], missing_lab_phenotype=counts['missing_lab_phenotype'],
            current_label_n=len(old), compared_with_current=len(comparable), disagreements=sum(not r['agreement'] for r in comparable),
            current_S_lab_R=sum(r['current_derived_label'] == 0 and r['laboratory_label'] == 1 for r in comparable),
            current_R_lab_S=sum(r['current_derived_label'] == 1 and r['laboratory_label'] == 0 for r in comparable),
            actual_mic_matching_isolates=sum(r['actual_mic_matches_database'] for r in statuses))
        coverage.append(summary)
        print('AUDITED', json.dumps(summary), flush=True)
    raw_fields = ['id', 'genome_id', 'genome_name', 'antibiotic', 'resistant_phenotype', 'evidence', 'measurement', 'measurement_sign',
        'measurement_value', 'measurement_unit', 'laboratory_typing_method', 'laboratory_typing_platform', 'testing_standard',
        'testing_standard_year', 'computational_method', 'computational_method_performance', 'pmid', 'owner', 'date_inserted', 'date_modified']
    write_table(OUT / 'records.tsv', [{k: ';'.join(map(str, r[k])) if isinstance(r.get(k), list) else r.get(k, '') for k in raw_fields} for r in rows], raw_fields)
    write_table(OUT / 'coverage.csv', coverage, list(coverage[0]), delimiter=',')
    write_table(OUT / 'laboratory_status_by_pair.tsv', all_status, list(all_status[0]))
    write_table(OUT / 'laboratory_labels_with_provenance.tsv', provenance, list(provenance[0]))
    write_table(OUT / 'comparison_with_current_labels.tsv', comparison_rows, list(comparison_rows[0]))
    write_table(OUT / 'label_disagreements.tsv', disagreements, list(comparison_rows[0]))
    summary = dict(genomes=len(cohort), records=len(rows), evidence_counts=dict(evidence_counts),
        measurement_units=dict(collections.Counter(r.get('measurement_unit', '(missing)') for r in rows if lab_record(r))),
        laboratory_methods=dict(collections.Counter(r.get('laboratory_typing_method', '(missing)') for r in rows if lab_record(r))),
        testing_standards=dict(collections.Counter(str(r.get('testing_standard')) + ' ' + str(r.get('testing_standard_year')) for r in rows if lab_record(r))),
        pmids=sorted({str(p) for r in rows if lab_record(r) for p in r.get('pmid', [])}), antibiotics=coverage,
        local_data_map_sha256=sha(local_map_path), model_training='not run; existing labels unchanged', retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(OUT / 'summary.json', summary)
    lines = ['# BV-BRC/PATRIC laboratory R/S audit', '',
        'Exact genome-ID queries for the existing 1,667-isolate cohort, eight antibiotics. Snapshot retrieved28October2026.',
        'Laboratory Method records are separated from Computational Method predictions. Binary candidates use the database-reported Resistant/Susceptible call; no universal MIC cutoff is applied.', '',
        '| Antibiotic | Laboratory S | Laboratory R | Intermediate | Usable R/S | Conflicting | Missing lab | Compared old labels | Disagreements |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in coverage:
        lines.append('| ' + r['antibiotic'] + ' | ' + ' | '.join(str(r[k]) for k in ['susceptible', 'resistant', 'intermediate', 'usable_binary', 'conflicting', 'missing_lab_record', 'compared_with_current', 'disagreements']) + ' |')
    lines += ['', '## Interpretation', '',
        '- Existing experiment labels remain unchanged. Candidates are stored separately under candidate_labels/.',
        '- Intermediate/nonbinary/missing/conflicting records are not silently converted to S or R.',
        '- The stored laboratory calls reflect the recorded testing standard and year; they are not reinterpreted under a newer breakpoint standard.',
        '- Direct PATRIC/BV-BRC genome IDs link the records to the cohort. This audit does not independently validate each local assembly sequence against the database assembly.',
        '- Laboratory MIC matches support a connection to local Actual MIC values only for matching genome/drug records; they do not establish provenance for every local field.',
        '- Existing metrics were trained/evaluated against MIC-derived targets and cannot be reported as performance on these laboratory labels. A new matched training/evaluation study is required.', '',
        '## Sources', '',
        '- API schema: https://www.bv-brc.org/api/doc/genome_amr',
        '- Evidence definitions: https://www.bv-brc.org/docs/quick_references/organisms_taxon/antimicrobial_resistance.html',
        '- Supporting publications: ' + ', '.join('https://pubmed.ncbi.nlm.nih.gov/' + p + '/' for p in summary['pmids']),
        '- Each raw batch has its exact query, HTTP headers, retrieval time and SHA256 in raw/*.metadata.json.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save(OUT / 'complete.json', dict(status='complete', genomes=len(cohort), records=len(rows),
        outputs={str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['complete.json', 'training.log', 'errors.log']}))
    print('COMPLETE', json.dumps({k: summary[k] for k in ['records', 'evidence_counts', 'measurement_units', 'laboratory_methods', 'testing_standards', 'pmids']}), flush=True)


if __name__ == '__main__':
    main()
