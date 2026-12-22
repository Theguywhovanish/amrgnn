import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ANTIBIOTICS = ['ceftriaxone', 'meropenem', 'gentamicin']

def main():
    for abx in ANTIBIOTICS:
        labels_path = os.path.join('data', 'kpn', f'ast_labels_{abx}.csv')
        out_dir = os.path.join('data', 'kpn', abx)
        
        labels = pd.read_csv(labels_path, dtype={'id': str})
        ids = labels['id'].tolist()
        
        train_ids, temp_ids, _, _ = train_test_split(
            ids, labels[abx], test_size=0.36, stratify=labels[abx], random_state=42)
        val_ids, test_ids = train_test_split(
            temp_ids, test_size=0.5555, stratify=labels.loc[labels['id'].isin(temp_ids), abx], random_state=42)
            
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        
        for name, id_list in [('whole', ids), ('train', train_ids), ('val', val_ids), ('predict', test_ids)]:
            with open(os.path.join(out_dir, f"{name}.ids"), 'w') as f:
                f.write('\n'.join(id_list))
        print(f'Splits written to {out_dir}')

if __name__ == '__main__': main()
