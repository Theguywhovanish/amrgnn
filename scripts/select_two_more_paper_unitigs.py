"""Paper-style target-specific unitig selection for the two additional drugs."""
import json
import select_paper_unitigs as selection


if __name__ == '__main__':
    selection.DRUGS = ['Levofloxacin', 'Imipenem']
    selection.OUT = selection.ROOT / 'experiments/paper_elastic_net_selection_two_more'
    selection.main()
    # Confirm the extension uses exactly the splits used in the logistic ablation.
    for number in range(1, 11):
        for drug in selection.DRUGS:
            previous = selection.ROOT / f'experiments/feature_engineering_mutations_two_more/inputs/split_{number:02d}' / drug / 'split.json'
            current = selection.OUT / f'split_{number:02d}' / drug / 'split.json'
            assert json.loads(previous.read_text()) == json.loads(current.read_text())
