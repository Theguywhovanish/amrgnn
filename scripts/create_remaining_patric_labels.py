"""Create train-ready PATRIC/BV-BRC laboratory R/S labels for remaining drugs.

Only explicit Resistant/Susceptible laboratory calls are retained. MIC values
are preserved as provenance but are never converted into R/S labels here.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATRIC = ROOT / 'PATRICdb'
COHORT = ROOT / 'experiments/gene_string_full/source_manifest.json'
OUT = ROOT / 'experiments/patric_remaining_labels_2026-11-13'
CURRENT = {'Ceftriaxone', 'Ciprofloxacin', 'Gentamicin', 'Imipenem',
           'Levofloxacin', 'Meropenem', 'Tetracycline', 'Tobramycin'}


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    return str(value or '').strip().strip('"')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = set(json.loads(COHORT.read_text(encoding='utf-8')))
    files = sorted(PATRIC.glob('BVBRC_genome_amr_Kleb_*_LaboratoryMethod.csv'))
    drugs = sorted({p.name.removeprefix('BVBRC_genome_amr_Kleb_').removesuffix('_LaboratoryMethod.csv')
                    for p in files} - CURRENT)
    coverage, long_rows, provenance = [], [], []
    for drug in drugs:
        path = PATRIC / f'BVBRC_genome_amr_Kleb_{drug}_LaboratoryMethod.csv'
        by_id = defaultdict(list)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                ident = clean(row.get('Genome ID'))
                phenotype = clean(row.get('Resistant Phenotype'))
                evidence = clean(row.get('Evidence')).casefold()
                if ident not in cohort or evidence != 'laboratory method':
                    continue
                by_id[ident].append(row)
        candidates, statuses = [], []
        for ident in sorted(cohort):
            records = by_id.get(ident, [])
            phenotypes = sorted({clean(r.get('Resistant Phenotype')) for r in records if clean(r.get('Resistant Phenotype'))})
            if not records:
                status = 'missing_lab_record'
            elif not phenotypes:
                status = 'missing_lab_phenotype'
            elif len(phenotypes) > 1:
                status = 'conflicting_lab_phenotypes'
            elif phenotypes[0] in {'Resistant', 'Susceptible'}:
                status = 'accepted_binary'
                label = int(phenotypes[0] == 'Resistant')
                candidates.append({'id': ident, drug: label})
                long_rows.append({'id': ident, 'antibiotic': drug, 'laboratory_label': label,
                                  'phenotype': phenotypes[0]})
                for record in records:
                    provenance.append({'id': ident, 'antibiotic': drug, 'laboratory_label': label,
                                       'phenotype': phenotypes[0], 'measurement': clean(record.get('Measurement')),
                                       'measurement_unit': clean(record.get('Measurement Unit')),
                                       'method': clean(record.get('Laboratory Typing Method')),
                                       'standard': f"{clean(record.get('Testing Standard'))} {clean(record.get('Testing Standard Year'))}".strip(),
                                       'record_id': clean(record.get('Genome ID'))})
            elif phenotypes[0] == 'Intermediate':
                status = 'intermediate'
            else:
                status = 'other_nonbinary'
            statuses.append(status)
        write_csv(OUT / f'labels_{drug}_patric_laboratory.csv', candidates, ['id', drug])
        count = Counter(statuses)
        coverage.append({'antibiotic': drug, 'cohort_n': len(cohort), 'usable_binary': len(candidates),
                         'susceptible': sum(r[drug] == 0 for r in candidates),
                         'resistant': sum(r[drug] == 1 for r in candidates), **count})
    write_csv(OUT / 'remaining_labels_long.csv', long_rows, ['id', 'antibiotic', 'laboratory_label', 'phenotype'])
    write_csv(OUT / 'provenance.tsv', provenance,
              ['id', 'antibiotic', 'laboratory_label', 'phenotype', 'measurement', 'measurement_unit', 'method', 'standard', 'record_id'])
    coverage_fields = ['antibiotic', 'cohort_n', 'usable_binary', 'susceptible', 'resistant',
                       'accepted_binary', 'missing_lab_record', 'missing_lab_phenotype',
                       'conflicting_lab_phenotypes', 'intermediate', 'other_nonbinary']
    for row in coverage:
        for field in coverage_fields:
            row.setdefault(field, 0)
    write_csv(OUT / 'coverage.csv', coverage, coverage_fields)
    (OUT / 'README.txt').write_text(
        'Source: local PATRICdb/BV-BRC LaboratoryMethod CSV exports.\n'
        'Cohort: experiments/gene_string_full/source_manifest.json.\n'
        'Labels retain only explicit laboratory Resistant/Susceptible calls.\n'
        'Intermediate, missing, nonbinary, computational-only, and conflicting records are excluded.\n'
        'MIC values are not converted into R/S labels because breakpoints are not applied.\n', encoding='utf-8')
    print(json.dumps({'antibiotics': drugs, 'coverage': coverage}, indent=2))


if __name__ == '__main__':
    main()
