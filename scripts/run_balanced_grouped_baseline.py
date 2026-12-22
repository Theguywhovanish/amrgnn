"""Rerun only the AMR-GNN + AMRFinder branch with balanced loss.

Existing lineage-grouped split plans and elastic-net selections are reused;
this isolates loss/imbalance effects without changing the data protocol.
"""
import json
from pathlib import Path
import train_combined_antibiotic_comparison as training
import run_lineage_grouped_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    (ROOT/'experiments/lineage_grouped_pilot', ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels', 'original'),
    (ROOT/'experiments/lineage_grouped_remaining_patric', ROOT/'experiments/patric_remaining_labels_2026-11-13', 'remaining'),
]

def main():
    training.BALANCED_LOSS = True
    pilot.MODELS = ['without_STRING']
    for source, labels, name in CONFIGS:
        plan = json.loads((source/'split_plan.json').read_text())
        out = ROOT/'experiments/lineage_grouped_balanced_baseline'/name
        out.mkdir(parents=True, exist_ok=True)
        pilot.OUT = out
        pilot.selector.OUT = source/'selection'
        pilot.LABELS = labels
        print('START', name, 'antibiotics', len(plan), 'folds', len(next(iter(plan.values()))), flush=True)
        pilot.train(plan, False)
        (out/'pipeline_status.json').write_text(json.dumps(dict(status='complete', loss='balanced_class_weights', model='without_STRING', antibiotics=sorted(plan)), indent=2))
        print('COMPLETE', name, flush=True)

if __name__ == '__main__': main()
