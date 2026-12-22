"""Lineage-grouped evaluation of the gated AMR-GNN + SMILES branch."""
import json
from pathlib import Path
import train_combined_antibiotic_comparison as training
import run_lineage_grouped_pilot as pilot
from train_joint_smiles import load_smiles, LABELS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    (ROOT/'experiments/lineage_grouped_pilot', ROOT/'experiments/bvbrc_rs_audit_2026-10-28/candidate_labels', 'original'),
    (ROOT/'experiments/lineage_grouped_remaining_patric', ROOT/'experiments/patric_remaining_labels_2026-11-13', 'remaining'),
]

def main():
    plans_by_source = [(source, labels, name, json.loads((source/'split_plan.json').read_text())) for source, labels, name in CONFIGS]
    all_drugs = sorted(set().union(*(set(plan) for _, _, _, plan in plans_by_source)))
    encoded, vocab = load_smiles(all_drugs)
    pilot.AMR_SMILES_TOKENS = encoded
    pilot.AMR_SMILES_VOCAB = len(vocab)
    pilot.MODELS = ['amr_smiles_gated']
    training.BALANCED_LOSS = True
    for source, labels, name, plan in plans_by_source:
        out = ROOT/'experiments/lineage_grouped_amr_smiles_gated'/name
        out.mkdir(parents=True, exist_ok=True)
        pilot.OUT = out
        pilot.selector.OUT = source/'selection'
        pilot.LABELS = labels
        # load_smiles uses the same canonical drug names for both label sets
        pilot.AMR_SMILES_TOKENS = {d: encoded[d] for d in plan}
        print('START', name, 'antibiotics', len(plan), 'folds', len(next(iter(plan.values()))), flush=True)
        pilot.train(plan, False)
        (out/'pipeline_status.json').write_text(json.dumps(dict(status='complete', loss='balanced_class_weights', model='amr_smiles_gated', antibiotics=sorted(plan)), indent=2))
        print('COMPLETE', name, flush=True)

if __name__ == '__main__': main()
