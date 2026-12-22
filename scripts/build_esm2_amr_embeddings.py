"""Build isolate-level ESM-2 embeddings from AMRFinder/virulence proteins.

Only proteins actually called by AMRFinderPlus are embedded.  The frozen ESM-2
vectors are mean-pooled within each isolate and saved as a compact tensor.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel

ROOT = Path(__file__).resolve().parents[1]

def read_fasta(path: Path):
    out, name, seq = {}, None, []
    for line in path.read_text(errors='ignore').splitlines():
        if line.startswith('>'):
            if name is not None: out[name] = ''.join(seq)
            name, seq = line[1:].split()[0], []
        else: seq.append(line.strip())
    if name is not None: out[name] = ''.join(seq)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='facebook/esm2_t6_8M_UR50D')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-length', type=int, default=512)
    ap.add_argument('--amr-only', action='store_true', help='exclude plus/stress/virulence calls')
    ap.add_argument('--out', default='experiments/esm2_amr_embeddings')
    args = ap.parse_args()
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = EsmModel.from_pretrained(args.model).eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device)
    rows, sequences = [], []
    for amr in (ROOT/'experiments/gene_string_full/isolates').glob('*/**/amrfinder.tsv'):
        isolate = amr.relative_to(ROOT/'experiments/gene_string_full/isolates').parts[0]
        faa = amr.parent/'annotation'/'annotation.faa'
        if not faa.exists(): continue
        try: tab = pd.read_csv(amr, sep='\t')
        except Exception: continue
        if 'Protein identifier' not in tab: continue
        if args.amr_only and 'Element type' in tab:
            tab = tab[tab['Element type'].astype(str).str.upper().eq('AMR')]
        fasta = read_fasta(faa)
        for pid in tab['Protein identifier'].dropna().astype(str).unique():
            seq = fasta.get(pid, '')
            if seq and len(seq) >= 10:
                rows.append((isolate, pid)); sequences.append(seq.replace('*',''))
    # Deduplicate exact protein sequences: the same AMR allele is commonly
    # called in many isolates, and ESM-2 need only encode it once.
    orig_sequences = sequences
    seq_to_idx, unique_sequences, occurrence_idx = {}, [], []
    for seq in orig_sequences:
        key = seq.upper()
        if key not in seq_to_idx:
            seq_to_idx[key] = len(unique_sequences); unique_sequences.append(key)
        occurrence_idx.append(seq_to_idx[key])
    sequences = unique_sequences
    occurrences_by_unique = [[] for _ in sequences]
    for k, uid in enumerate(occurrence_idx): occurrences_by_unique[uid].append(k)
    isolates = sorted({p.name for p in (ROOT/'experiments/gene_string_full/isolates').iterdir() if p.is_dir()})
    sums, counts = {}, {}
    with torch.inference_mode():
        for start in range(0, len(sequences), args.batch_size):
            batch = sequences[start:start+args.batch_size]
            enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=args.max_length).to(device)
            h = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).to(h.dtype)
            emb = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
            for j, e in enumerate(emb.detach().cpu()):
                uid = start + j
                for k in occurrences_by_unique[uid]:
                        iso = rows[k][0]
                        sums[iso] = sums.get(iso, torch.zeros_like(e)) + e
                        counts[iso] = counts.get(iso, 0) + 1
    dim = model.config.hidden_size
    mat = torch.zeros((len(isolates), dim), dtype=torch.float32)
    n = []
    for i, iso in enumerate(isolates):
        if iso in sums: mat[i] = sums[iso] / counts[iso]
        n.append(counts.get(iso, 0))
    torch.save(mat, out/'embeddings.pt')
    (out/'isolate_order.json').write_text(json.dumps(isolates, indent=2))
    pd.DataFrame({'isolate_id':isolates, 'n_proteins':n}).to_csv(out/'coverage.csv', index=False)
    (out/'manifest.json').write_text(json.dumps({'model':args.model,'isolates':len(isolates),'sequences':len(sequences),'hidden_size':dim,'device':str(device)}, indent=2))
    print(json.dumps({'isolates':len(isolates),'sequences':len(sequences),'hidden_size':dim,'device':str(device)}))

if __name__ == '__main__': main()
