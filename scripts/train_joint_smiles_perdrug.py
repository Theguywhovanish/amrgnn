"""Joint SMILES model with antibiotic-specific genomic feature matrices.

Unlike the first pilot, each antibiotic retains its own selected-unitig
representation.  The genomic GNN, SMILES encoder, and classifier are trained
jointly across antibiotic/isolate pairs.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split

from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_string_rs_exploratory import metrics, sha
from train_joint_smiles import LABELS, load_smiles, make_split, SmilesEncoder

ROOT = Path(__file__).resolve().parents[1]

class JointPerDrug(nn.Module):
    def __init__(self, n_features, vocab_size):
        super().__init__()
        self.genomic = Genomic(n_features, 32)
        self.smiles = SmilesEncoder(vocab_size, 32)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 1))

    def classify(self, genome, graphs, node_index, drug_tokens):
        g = self.genomic(genome, graphs)[node_index]
        s = self.smiles(drug_tokens)
        return self.head(torch.cat([g, s], dim=1)).flatten()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', default='experiments/joint_smiles_perdrug'); ap.add_argument('--epochs', type=int, default=100); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    out = ROOT / args.output; out.mkdir(parents=True, exist_ok=True)
    drugs = list(LABELS); smiles, vocab = load_smiles(drugs)
    labels = {d: pd.read_csv(p, dtype={'id': str}).set_index('id')[d].dropna().astype(int).to_dict() for d,p in LABELS.items()}
    ids = sorted(set.intersection(*(set(x) for x in labels.values())))
    train_ids, val_ids, test_ids = make_split(ids, labels, 222); all_ids = sorted(train_ids | val_ids | test_ids); pos = {x:i for i,x in enumerate(all_ids)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda': raise RuntimeError('GPU expected for the training run')
    torch.set_num_threads(4); random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222)
    features, graphs = {}, {}
    for d in drugs:
        fd = ROOT / ('data/node_features' if d == 'Ceftriaxone' else f'data/node_features_{d}')
        features[d] = torch.stack([torch.load(fd/(i+'.pt'), weights_only=True).float().flatten() for i in all_ids]).to(device)
        frame = pd.read_csv(ROOT/'data/edge_matrices/snps_adj_matrix_573.csv', index_col=0, dtype=str); frame.index = frame.index.astype(str)
        frame2 = pd.read_csv(ROOT/'data/edge_matrices/fcgr_adj_matrix_573.csv', index_col=0, dtype=str); frame2.index = frame2.index.astype(str)
        graphs[d] = [normalized_adjacency(frame.loc[all_ids, all_ids].to_numpy()).to(device), normalized_adjacency(frame2.loc[all_ids, all_ids].to_numpy()).to(device)]
    model = JointPerDrug(features[drugs[0]].shape[1], len(vocab)).to(device); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    drug_index = {d:i for i,d in enumerate(drugs)}
    tokens = {d: torch.tensor([smiles[d]], dtype=torch.long, device=device) for d in drugs}
    train_pos = {d: torch.tensor([pos[i] for i in train_ids], device=device) for d in drugs}; val_pos = {d: torch.tensor([pos[i] for i in val_ids], device=device) for d in drugs}; test_pos = {d: torch.tensor([pos[i] for i in test_ids], device=device) for d in drugs}
    weights = {}
    for d in drugs:
        yy = torch.tensor([labels[d][i] for i in train_ids], dtype=torch.float32, device=device); weights[d] = (yy == 0).sum() / (yy == 1).sum()
    max_epochs = 2 if args.smoke else args.epochs; best=float('inf'); best_state=None; stale=0; history=[]; start=time.monotonic()
    for epoch in range(1,max_epochs+1):
        model.train(); opt.zero_grad(set_to_none=True); losses=[]
        for d in drugs:
            ix=train_pos[d]; yy=torch.tensor([labels[d][i] for i in train_ids], dtype=torch.float32, device=device)
            lg=model.classify(features[d], graphs[d], ix, tokens[d].expand(len(ix),-1)); raw=nn.functional.binary_cross_entropy_with_logits(lg, yy, reduction='none'); ww=torch.where(yy==1, weights[d], torch.ones_like(yy)); losses.append((raw*ww).mean())
        loss=torch.stack(losses).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        model.eval(); vloss=[]
        with torch.no_grad():
            for d in drugs:
                ix=val_pos[d]; yy=torch.tensor([labels[d][i] for i in val_ids], dtype=torch.float32, device=device); lg=model.classify(features[d], graphs[d], ix, tokens[d].expand(len(ix),-1)); raw=nn.functional.binary_cross_entropy_with_logits(lg, yy, reduction='none'); ww=torch.where(yy==1, weights[d], torch.ones_like(yy)); vloss.append((raw*ww).mean())
        val_loss=float(torch.stack(vloss).mean()); history.append(dict(epoch=epoch,train_loss=float(loss.detach()),validation_loss=val_loss,seconds=time.monotonic()-start))
        if val_loss < best: best=val_loss; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale += 1
        if epoch==1 or epoch%5==0: print('epoch',epoch,'train',round(float(loss.detach()),4),'val',round(val_loss,4),flush=True)
        if not args.smoke and stale>=15: break
    model.load_state_dict(best_state); model.eval(); records=[]; pred_rows=[]
    with torch.no_grad():
        for d in drugs:
            ix=test_pos[d]; prob=torch.sigmoid(model.classify(features[d],graphs[d],ix,tokens[d].expand(len(ix),-1))).cpu().numpy(); truth=np.array([labels[d][i] for i in test_ids],dtype=int); records.append(dict(antibiotic=d,model='joint_perdrug_genomic_smiles',**metrics(truth,prob))); pred_rows += [dict(isolate_id=i,antibiotic=d,label=int(y),probability=float(p)) for i,y,p in zip(test_ids,truth,prob)]
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False); pd.DataFrame(pred_rows).to_csv(out/'test_predictions.csv',index=False); torch.save(best_state,out/'best.pt')
    manifest=dict(status='smoke_complete' if args.smoke else 'complete',model='shared GNN weights + antibiotic-specific unitigs/graphs + shared character-CNN SMILES',drugs=drugs,isolates=len(all_ids),pairs=len(all_ids)*len(drugs),split_sizes=dict(train=len(train_ids),validation=len(val_ids),test=len(test_ids)),unitig_features=int(features[drugs[0]].shape[1]),smiles_vocab=len(vocab),epochs=len(history),best_validation_loss=best,elapsed_seconds=time.monotonic()-start,label_sha256={d:sha(p) for d,p in LABELS.items()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); (out/'history.json').write_text(json.dumps(history,indent=2)); (out/'progress.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))

if __name__ == '__main__': main()
