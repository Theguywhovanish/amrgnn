"""Run the established six-model comparison afresh with audited laboratory R/S.

Creates separate, inspectable runner copies; never modifies historical inputs.
"""
import json
import subprocess
import sys
from pathlib import Path
from train_string_rs_exploratory import sha, save

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/laboratory_rs_2026-10-28'
AUDIT = ROOT / 'experiments/bvbrc_rs_audit_2026-10-28'

def replace_once(source, old, new):
    assert source.count(old) == 1, repr(old)
    return source.replace(old, new)

def main():
    BASE.mkdir(exist_ok=True)
    receipt = json.loads((AUDIT / 'complete.json').read_text())
    for name, expected in receipt['outputs'].items():
        assert sha(AUDIT / name) == expected, name
    label_expr = "ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels'/f'labels_{drug}_bvbrc_laboratory.csv'"
    source = (ROOT / 'scripts/train_string_rs_exploratory.py').read_text()
    source = replace_once(source, "ROOT/'data'/('labels.csv' if drug=='Ceftriaxone' else f'labels_{drug}.csv')", label_expr) if source.count("ROOT/'data'/('labels.csv' if drug=='Ceftriaxone' else f'labels_{drug}.csv')") == 1 else source.replace("ROOT/'data'/('labels.csv' if drug=='Ceftriaxone' else f'labels_{drug}.csv')", label_expr)
    source = source.replace('Historical labels derived from Predicted MIC > 2; not verified clinical R/S', 'BV-BRC laboratory-reported R/S; Intermediate and missing excluded; CLSI 2017')
    source = source.replace('derived_label=', 'laboratory_label=')
    source = source.replace('These results do not validate clinical R/S or reproduce the historical 10-split genomic benchmark.', 'Laboratory-label exploratory holdout; not a reproduction of the historical ten-split benchmark.')
    first = ROOT / 'scripts/train_laboratory_string_generated.py'
    first.write_text(source)
    source = (ROOT / 'scripts/train_combined_antibiotic_comparison.py').read_text()
    source = replace_once(source, "STRING = ROOT / 'experiments/string_rs_exploratory'", "STRING = ROOT / 'experiments/laboratory_rs_2026-10-28/string_baselines'")
    source = replace_once(source, "drugs=[d for d in DRUGS if d != 'Meropenem']", 'drugs=DRUGS')
    begin = source.index('    if not args.smoke:\n        meropenem =')
    end = source.index('    original_manifest =', begin)
    source = source[:begin] + source[end:]
    source = replace_once(source, "ROOT / 'data' / ('labels.csv' if drug == 'Ceftriaxone' else f'labels_{drug}.csv')", label_expr)
    source = source.replace('previous_predictions.derived_label', 'previous_predictions.laboratory_label').replace('derived_label=', 'laboratory_label=')
    source = source.replace('Historical Predicted MIC-derived R/S labels.', 'BV-BRC laboratory-reported R/S labels; Intermediate and missing excluded.')
    source = source.replace('Predicted MIC > 2; clinical provenance unverified', 'BV-BRC Laboratory Method R/S, CLSI 2017; Intermediate excluded')
    source = source.replace('STRING/logistic scores and all Meropenem scores are reused from verified completed runs; the other four models are newly trained for each remaining drug.', 'All six models are freshly trained on laboratory labels; STRING/logistic are loaded from the first stage of this run.')
    source = source.replace('Historical Predicted MIC > 2 labels have unverified clinical provenance.', 'Laboratory categories are retained as reported under CLSI 2017; Intermediate samples are excluded per antibiotic.')
    second = ROOT / 'scripts/train_laboratory_combined_generated.py'
    second.write_text(source)
    for path in [first, second]:
        compile(path.read_text(), str(path), 'exec')
    save(BASE / 'run_manifest.json', dict(label_source='Audited BV-BRC Laboratory Method; S=0 R=1, I excluded',
        protocol='Fresh stratified 80/10/10 per drug, seed222/223, all six models share IDs',
        audit_receipt_sha256=sha(AUDIT/'complete.json'), runners={p.name:sha(p) for p in [first,second]},
        limitations=['Existing preselected unitigs reused; possible selection leakage', 'Transductive isolate graphs', 'One split, no confidence intervals']))
    for script, output in [(first, BASE/'string_baselines'), (second, BASE/'comparison')]:
        print('STARTING', script.name, flush=True)
        subprocess.run([sys.executable, '-u', str(script), '--output', str(output)], cwd=ROOT, check=True)
    save(BASE/'complete.json', dict(status='complete', comparison_receipt_sha256=sha(BASE/'comparison/complete.json')))
    print('LABORATORY RETRAINING COMPLETE', flush=True)

if __name__ == '__main__':
    main()
