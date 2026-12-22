"""All-18 shuffled ESM-2 control using identical folds and training settings."""
import os, subprocess, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'experiments/esm2_amr_embeddings/embeddings.pt'
out=ROOT/'experiments/esm2_amr_embeddings/embeddings_shuffled.pt'
g=torch.Generator().manual_seed(20261127)
emb=torch.load(src,weights_only=True)
perm=torch.randperm(len(emb),generator=g)
torch.save(emb[perm].clone(),out)
env=os.environ.copy(); env['ESM2_EMBEDDING_PATH']=str(out); env['ESM2_RUN_TAG']='_shuffled'
common=['--ablation','full','--folds','10']
for script in ['scripts/train_amr_esm2_smiles_10fold.py','scripts/train_amr_esm2_remaining_10fold.py','scripts/train_amr_esm2_levo_imipenem_10fold.py']:
    subprocess.run([sys.executable,script,*common],cwd=ROOT,env=env,check=True)
print('SHUFFLED CONTROL COMPLETE')
