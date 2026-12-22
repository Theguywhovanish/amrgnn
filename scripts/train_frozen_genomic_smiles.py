"""Frozen antibiotic-specific AMR-GNN embeddings + shared SMILES fusion.

Each antibiotic gets its own genomic GNN trained only on the training isolates.
The GNNs are then frozen; a small shared SMILES encoder and fusion head are
trained on isolate--antibiotic pairs. This avoids forcing one genomic encoder
to represent incompatible antibiotic-specific unitig selections.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

from train_combined_rs_pilot import Genomic, normalized_adjacency
from train_string_rs_exploratory import metrics, sha
from train_joint_smiles import LABELS, load_smiles, make_split, SmilesEncoder

ROOT = Path(__file__).resolve().parents[1]

class Fusion(nn.Module):
    def __init__(self, vocab_size):
        super().__init__(); self.smiles = SmilesEncoder(vocab_size, 32)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
    def forward(self, genome, tokens):
        return self.head(torch.cat([genome, self.smiles(tokens)], dim=1)).flatten()

def train_encoder(x, graphs, y, train, val, epochs, device):
    model = Genomic(x.shape[1], 32).to(device); head = nn.Linear(32, 1).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
    n0 = (y[train] == 0).sum(); n1 = (y[train] == 1).sum()
    w0 = len(train) / (2 * n0); w1 = len(train) / (2 * n1)
    best, best_state, stale, hist = float('inf'), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train(); head.train(); opt.zero_grad(set_to_none=True)
        emb = model(x, graphs); logits = head(emb[train]).flatten()
        raw = nn.functional.binary_cross_entropy_with_logits(logits, y[train], reduction='none')
        w = torch.where(y[train] == 1, w1, w0); loss = (raw*w).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()), 5); opt.step()
        model.eval(); head.eval()
        with torch.no_grad():
            vl = head(model(x, graphs)[val]).flatten(); rawv=nn.functional.binary_cross_entropy_with_logits(vl,y[val],reduction='none'); wv=torch.where(y[val]==1,w1,w0); score=float((rawv*wv).mean())
        hist.append((epoch,float(loss.detach()),score))
        if score < best: best=score; stale=0; best_state={'model':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'head':{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}}
        else: stale += 1
        if stale >= 12: break
    model.load_state_dict(best_state['model']); model.eval()
    with torch.no_grad(): embedding=model(x,graphs).detach().cpu()
    del model, head, opt; torch.cuda.empty_cache()
    return embedding, dict(epochs=len(hist),best_validation_loss=best)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='experiments/frozen_genomic_smiles'); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    out=ROOT/args.output; out.mkdir(parents=True,exist_ok=True); drugs=list(LABELS); smiles,vocab=load_smiles(drugs)
    labels={d:pd.read_csv(p,dtype={'id':str}).set_index('id')[d].dropna().astype(int).to_dict() for d,p in LABELS.items()}; ids=sorted(set.intersection(*(set(x) for x in labels.values()))); train_ids,val_ids,test_ids=make_split(ids,labels,222); all_ids=sorted(train_ids|val_ids|test_ids); pos={s:i for i,s in enumerate(all_ids)}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('GPU expected')
    torch.set_num_threads(4); random.seed(222); np.random.seed(222); torch.manual_seed(222); torch.cuda.manual_seed_all(222); started=time.monotonic()
    embeddings={}; encoder_info={}
    for d in drugs:
        fd=ROOT/('data/node_features' if d=='Ceftriaxone' else f'data/node_features_{d}'); x=torch.stack([torch.load(fd/(i+'.pt'),weights_only=True).float().flatten() for i in all_ids]).to(device)
        graphs=[]
        for name in ['snps_adj_matrix_573.csv','fcgr_adj_matrix_573.csv']:
            f=pd.read_csv(ROOT/'data/edge_matrices'/name,index_col=0,dtype=str); f.index=f.index.astype(str); graphs.append(normalized_adjacency(f.loc[all_ids,all_ids].to_numpy()).to(device))
        y=torch.tensor([labels[d][i] for i in all_ids],dtype=torch.float32,device=device); tr=torch.tensor([pos[i] for i in train_ids],device=device); va=torch.tensor([pos[i] for i in val_ids],device=device)
        embeddings[d],encoder_info[d]=train_encoder(x,graphs,y,tr,va,2 if args.smoke else args.epochs,device); print('encoder complete',d,encoder_info[d],flush=True); del x,graphs,y,tr,va
    fusion=Fusion(len(vocab)).to(device); opt=torch.optim.Adam(fusion.parameters(),lr=1e-3,weight_decay=1e-4); tr_ids=list(train_ids); va_ids=list(val_ids); te_ids=list(test_ids); token={d:torch.tensor([smiles[d]],dtype=torch.long,device=device) for d in drugs}; weights={d:(torch.tensor(len(tr_ids)/(2*sum(labels[d][i]==0 for i in tr_ids)),device=device),torch.tensor(len(tr_ids)/(2*sum(labels[d][i]==1 for i in tr_ids)),device=device)) for d in drugs}; best=float('inf'); best_state=None; stale=0; hist=[]; max_epochs=2 if args.smoke else args.epochs
    for epoch in range(1,max_epochs+1):
        fusion.train(); opt.zero_grad(set_to_none=True); losses=[]
        for d in drugs:
            ix=torch.tensor([pos[i] for i in tr_ids]); g=embeddings[d][ix].to(device); yy=torch.tensor([labels[d][i] for i in tr_ids],dtype=torch.float32,device=device); lg=fusion(g,token[d].expand(len(ix),-1)); raw=nn.functional.binary_cross_entropy_with_logits(lg,yy,reduction='none'); losses.append((raw*torch.where(yy==1,weights[d][1],weights[d][0])).mean())
        loss=torch.stack(losses).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(fusion.parameters(),5); opt.step(); fusion.eval(); vloss=[]
        with torch.no_grad():
            for d in drugs:
                ix=torch.tensor([pos[i] for i in va_ids]); g=embeddings[d][ix].to(device); yy=torch.tensor([labels[d][i] for i in va_ids],dtype=torch.float32,device=device); lg=fusion(g,token[d].expand(len(ix),-1)); raw=nn.functional.binary_cross_entropy_with_logits(lg,yy,reduction='none'); vloss.append((raw*torch.where(yy==1,weights[d][1],weights[d][0])).mean())
        score=float(torch.stack(vloss).mean()); hist.append(dict(epoch=epoch,train_loss=float(loss.detach()),validation_loss=score,seconds=time.monotonic()-started));
        if score<best: best=score; stale=0; best_state={k:v.detach().cpu().clone() for k,v in fusion.state_dict().items()}
        else: stale+=1
        if epoch==1 or epoch%5==0: print('fusion epoch',epoch,'train',round(float(loss.detach()),4),'val',round(score,4),flush=True)
        if not args.smoke and stale>=15: break
    fusion.load_state_dict(best_state); fusion.eval(); records=[]; rows=[]
    with torch.no_grad():
        for d in drugs:
            ix=torch.tensor([pos[i] for i in te_ids]); prob=torch.sigmoid(fusion(embeddings[d][ix].to(device),token[d].expand(len(ix),-1))).cpu().numpy(); truth=np.array([labels[d][i] for i in te_ids],dtype=int); records.append(dict(antibiotic=d,model='frozen_genomic_smiles',**metrics(truth,prob))); rows += [dict(isolate_id=i,antibiotic=d,label=int(y),probability=float(p)) for i,y,p in zip(te_ids,truth,prob)]
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False); pd.DataFrame(rows).to_csv(out/'test_predictions.csv',index=False); torch.save(best_state,out/'fusion_best.pt'); manifest=dict(status='smoke_complete' if args.smoke else 'complete',model='antibiotic-specific frozen AMR-GNN embeddings + shared SMILES fusion',drugs=drugs,isolates=len(all_ids),pairs=len(all_ids)*len(drugs),split_sizes={'train':len(tr_ids),'validation':len(va_ids),'test':len(te_ids)},epochs=len(hist),best_validation_loss=best,encoder_info=encoder_info,elapsed_seconds=time.monotonic()-started,label_sha256={d:sha(p) for d,p in LABELS.items()}); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); (out/'history.json').write_text(json.dumps(hist,indent=2)); (out/'progress.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
