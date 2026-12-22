import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

LABELS_PATH = os.path.join('data', 'kpn', 'ast_labels.csv')
OUT_DIR = os.path.join('data', 'kpn', 'ciprofloxacin')

def main():
    labels = pd.read_csv(LABELS_PATH, dtype={'PATRIC ID': str})
    ids = labels['PATRIC ID'].tolist()
    
    # stratify by label
    train_ids, temp_ids, _, _ = train_test_split(
        ids, labels['RS'], test_size=0.36, stratify=labels['RS'], random_state=42)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.5555, stratify=labels.loc[labels['PATRIC ID'].isin(temp_ids), 'RS'], random_state=42)
        
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    
    for name, id_list in [('whole', ids), ('train', train_ids), ('val', val_ids), ('predict', test_ids)]:
        with open(os.path.join(OUT_DIR, f"{name}.ids"), 'w') as f:
            f.write('\n'.join(id_list))
    print('Splits written to', OUT_DIR)

if __name__ == '__main__':
    main()
