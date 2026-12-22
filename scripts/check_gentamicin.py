import pandas as pd

labels = pd.read_csv('data/kpn/ast_labels_gentamicin.csv')
print("Gentamicin class distribution:", labels['gentamicin'].value_counts().to_dict())

# Check split files
with open('data/kpn/gentamicin/val.ids') as f:
    val_ids = [x.strip() for x in f.readlines()]
val_labels = labels[labels['id'].isin(val_ids)]
print("Val split distribution:", val_labels['gentamicin'].value_counts().to_dict())
print("Val size:", len(val_ids))
