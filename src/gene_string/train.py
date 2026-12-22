"""Aligned, masked censored-MIC experiments A/B/C/D; validation selects checkpoints."""
import copy
import json
import math
import random
from pathlib import Path
from .common import *

def mic_metrics(pred,bounds,ops,mask,antibiotics):
    import numpy as np
    rows=[]
    for j,abx in enumerate(antibiotics):
        valid=mask[:,j]
        exact=valid & (ops[:,j]=="=")
        censored=valid & ~exact
        e=pred[exact,j]-bounds[exact,j]
        violations=[]
        for p,b,op in zip(pred[censored,j],bounds[censored,j],ops[censored,j]):
            violates=(p<=b if op==">" else p<b if op==">=" else p>=b if op=="<" else p>b)
            distance=max(0,b-p) if op.startswith(">") else max(0,p-b)
            violations.append((violates,distance))
        rows.append(dict(antibiotic=abx,n=int(valid.sum()),n_exact=int(exact.sum()),n_censored=int(censored.sum()),
            mae_log2_exact=float(abs(e).mean()) if len(e) else None,
            rmse_log2_exact=float(np.sqrt((e**2).mean())) if len(e) else None,
            essential_agreement_exact=float((abs(e)<=1).mean()) if len(e) else None,
            censored_bound_violation_rate=float(np.mean([v[0] for v in violations])) if violations else None,
            censored_bound_distance_log2=float(np.mean([v[1] for v in violations])) if violations else None))
    return rows

def training_data(cfg,out,limit,need_gene,need_genomic):
    import numpy as np
    import torch
    if cfg["protocol"]!="transductive":
        raise Blocked("Inductive genomic protocol not implemented; refusing to relabel transductive experiments")
    order=read_table(required(out/"isolate_order.tsv"))
    order=order[:limit] if limit else order
    ids=[r["isolate_id"] for r in order]
    if len(set(ids))!=len(ids):
        raise Blocked("Duplicate isolate order")
    split=json.loads(required(out/"split.json").read_text())["assignments"]
    labels=read_table(required(out/"labels.tsv"))
    antibiotics=sorted({r["antibiotic"] for r in labels})
    ai={a:j for j,a in enumerate(antibiotics)};ii={i:j for j,i in enumerate(ids)}
    bounds=np.zeros((len(ids),len(antibiotics)),dtype=np.float32)
    ops=np.full(bounds.shape,"",dtype="<U2");mask=np.zeros(bounds.shape,dtype=bool)
    for row in labels:
        if row["isolate_id"] in ii and row["label_status"]=="valid":
            a,b=ii[row["isolate_id"]],ai[row["antibiotic"]]
            bounds[a,b]=float(row["log2_bound"]);ops[a,b]=row["operator"];mask[a,b]=True
    code=np.where(np.char.startswith(ops,">"),1,np.where(np.char.startswith(ops,"<"),-1,0))
    data=dict(ids=ids,antibiotics=antibiotics,bounds=torch.tensor(bounds),codes=torch.tensor(code),
              mask=torch.tensor(mask),ops=ops)
    for subset in ["train","validation","test"]:
        data[subset]=torch.tensor([i for i,ident in enumerate(ids) if split.get(ident)==subset],dtype=torch.long)
        if not len(data[subset]) or not data["mask"][data[subset]].any():
            raise Blocked(f"No labeled {subset} samples; increase pilot size")
    if need_gene:
        graph_manifest=json.loads(required(out/"graph_manifest.json").read_text())
        verify_checksums(graph_manifest.get("input_checksums"), "gene graph input")
        verify_checksums(graph_manifest.get("output_checksums"), "gene graph output")
        if graph_manifest.get("config")!=cfg:
            raise Blocked("Gene graph config changed; rerun graph")
        nodes=[r["canonical_gene_id"] for r in read_table(required(out/"node_order.tsv"))]
        all_presence=read_table(required(out/"gene_presence.tsv"))
        if not nodes or len(nodes)!=len(set(nodes)):
            raise Blocked("Empty or duplicate canonical gene order")
        if [r["isolate_id"] for r in all_presence] != [r["isolate_id"] for r in read_table(out/"isolate_order.tsv")]:
            raise Blocked("Presence/isolate order mismatch")
        byid={r["isolate_id"]:r for r in all_presence}
        try:
            presence=np.array([[float(byid[i][n]) for n in nodes] for i in ids],dtype=np.float32)
        except (KeyError,ValueError) as exc:
            raise Blocked("Missing/error gene presence; annotation must succeed for the complete evaluation cohort") from exc
        if not np.isin(presence,[0,1]).all():
            raise Blocked("Gene presence must contain 0/1 after successful processing")
        nodeidx={n:i for i,n in enumerate(nodes)}
        edges=[];weights=[]
        for row in read_table(required(out/"edges.tsv")):
            a,b=nodeidx[row["source"]],nodeidx[row["target"]]
            edges.extend([(a,b),(b,a)]);weights.extend([float(row["weight"])]*2)
        data.update(presence=torch.tensor(presence),gene_edges=torch.tensor(edges,dtype=torch.long).reshape(-1,2).T,
                    gene_weights=torch.tensor(weights),nodes=nodes)
    if need_genomic:
        import pandas as pd
        ready=json.loads(required(out/"genomic_ready.json").read_text())
        if ready["protocol"]!=cfg["protocol"] or ready["split_sha256"]!=digest(out/"split.json") or ready["isolate_ids"]!=ids:
            raise Blocked("Genomic provenance, split, protocol or cohort mismatch")
        for p,h in ready["checksums"].items():
            if digest(required(p))!=h:
                raise Blocked(f"Genomic checksum mismatch: {p}")
        if ready.get("config_sha256")!=fingerprint(cfg):
            raise Blocked("Genomic config changed; rerun genomic")
        verify_checksums(ready.get("preprocessing_checksums"), "genomic preprocessing code")
        current=json.loads((out/"source_manifest.json").read_text())
        if ready["source_sha256"]!={i:current[i]["sha256"] for i in ids}:
            raise Blocked("Genomic inputs differ from current genomes")
        x=torch.stack([torch.load(Path(ready["features"])/f"{i}.pt",weights_only=True,map_location="cpu") for i in ids]).float()
        if x.ndim!=2 or not torch.isfinite(x).all():
            raise Blocked("Invalid genomic feature matrix")
        edges=[]
        for name in ["adjacency_1","adjacency_2"]:
            frame=pd.read_csv(ready[name],dtype=str)
            frame=frame.set_index(frame.columns[0])
            if set(frame.index)!=set(ids) or set(frame.columns)!=set(ids):
                raise Blocked("Genomic adjacency IDs differ from the feature cohort")
            a=frame.loc[ids,ids].astype(float).to_numpy()
            if not np.isfinite(a).all() or not np.allclose(a,a.T) or not np.isin(a,[0,1]).all():
                raise Blocked("Expected symmetric binary adjacency from existing preprocessing")
            edges.append(torch.tensor(np.stack(np.nonzero(a)),dtype=torch.long))
        data.update(genomic_x=x,genomic_edges=edges)
    return data

def experiment(cfg,out,mode,limit=12,smoke=False):
    if not cfg["labels"]["provenance_reviewed"] or not cfg["labels"]["units"]:
        raise Blocked("Actual MIC assay provenance/units unverified: set labels.provenance_reviewed and labels.units only after review")
    if cfg["labels"]["source"]!="Actual MIC":
        raise Blocked("Only Actual MIC can be the target; Predicted MIC is forbidden")
    import numpy as np
    import torch
    from torch import nn
    from .models import SharedGeneGNN,ExistingGenomicEncoder,CombinedModel,interval_loss
    data=training_data(cfg,out,limit,mode in ["B","C","D"],mode in ["A","C"])
    torch.manual_seed(cfg["seed"]);np.random.seed(cfg["seed"]);random.seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])
    tr=cfg["training"]
    device=torch.device("cuda" if tr["device"]=="auto" and torch.cuda.is_available() else
                        "cpu" if tr["device"]=="auto" else tr["device"])
    artifacts=["labels.tsv","split.json","isolate_order.tsv","source_manifest.json"]
    if mode in ["B","C","D"]:
        artifacts+=["gene_presence.tsv","node_order.tsv","edges.tsv","protein_string_mapping.tsv","mapping_manifest.json","graph_manifest.json"]
    if mode in ["A","C"]:
        artifacts+=["genomic_ready.json"]
    provenance=dict(config=cfg,mode=mode,cohort=data["ids"],smoke=smoke,
        input_checksums={p:digest(out/p) for p in artifacts},
        code_checksums={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
        original_model_sha256=digest("src/models.py"),torch_version=str(torch.__version__))
    key=fingerprint(provenance)
    folder=out/"experiments"/mode/key;folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/"provenance.json",provenance,immutable=True)
    if (folder/"complete.json").exists():
        done=json.loads((folder/"complete.json").read_text())
        if all(digest(required(folder/p))==h for p,h in done["checksums"].items()):
            return json.loads((folder/"metrics.json").read_text())
        raise Blocked("Experiment cache corrupted")
    gene=None;genomic=None
    if mode in ["B","C"]:
        gene=SharedGeneGNN(len(data["nodes"]),data["gene_edges"],data["gene_weights"],tr["hidden"],tr["dropout"])
    if mode in ["A","C"]:
        from omegaconf import OmegaConf
        gcfg=OmegaConf.load("conf/config.yaml")
        gcfg.gnn.layer_name="GCN";gcfg.gnn.c_hidden=tr["hidden"]
        genomic=ExistingGenomicEncoder(gcfg,data["genomic_x"].shape[1])
    if mode=="D":
        model=nn.Linear(len(data["nodes"]),len(data["antibiotics"]))
    else:
        model=CombinedModel(mode,len(data["antibiotics"]),gene,genomic,tr["hidden"],tr["dropout"])
    model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=tr["lr"],weight_decay=1e-4)
    d={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in data.items()}
    if "genomic_edges" in d:
        d["genomic_edges"]=[e.to(device) for e in d["genomic_edges"]]
    def forward(indices):
        if mode=="D":
            return model(d["presence"][indices])
        return model(indices,d.get("presence"),d.get("genomic_x"),d.get("genomic_edges"))
    def checkpoint(payload, name):
        target=folder/name
        temporary=target.with_suffix(".pt.tmp")
        torch.save(payload,temporary)
        os.replace(temporary,target)
    start_epoch=0;best=float("inf");history=[]
    if (folder/"last.pt").exists():
        last=torch.load(folder/"last.pt",weights_only=True,map_location=device)
        model.load_state_dict(last["model"]);optimizer.load_state_dict(last["optimizer"])
        start_epoch=last["epoch"]+1;best=last["best"];history=last["history"]
        torch.set_rng_state(last["rng"].cpu())
        if device.type=="cuda" and last.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in last["cuda_rng"]])
    epochs=min(2,tr["epochs"]) if smoke else tr["epochs"]
    for epoch in range(start_epoch,epochs):
        model.train();train=d["train"];shuffle=torch.randperm(len(train),device=device)
        for indices in train[shuffle].split(tr["batch_size"]):
            if not d["mask"][indices].any():
                continue
            optimizer.zero_grad()
            prediction=forward(indices)
            loss=interval_loss(prediction,d["bounds"][indices],d["codes"][indices],d["mask"][indices])
            if not torch.isfinite(loss):
                raise Blocked("Nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        model.eval()
        with torch.no_grad():
            v=d["validation"]
            vp=torch.cat([forward(part) for part in v.split(tr["batch_size"])])
            validation=float(interval_loss(vp,d["bounds"][v],d["codes"][v],d["mask"][v]))
        history.append(dict(epoch=epoch,validation_interval_mse=validation))
        if validation<best:
            best=validation
            checkpoint(dict(model=model.state_dict(),epoch=epoch,provenance=provenance),"best.pt")
        checkpoint(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best=best,
            history=history,rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None),"last.pt")
    model.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location=device)["model"])
    model.eval()
    # Smoke runs never evaluate test; final experiment evaluates test after validation selection.
    subset="validation" if smoke else "test"
    index=d[subset];cpuindex=index.cpu().numpy()
    with torch.no_grad():
        prediction=torch.cat([forward(part) for part in index.split(tr["batch_size"])]).cpu().numpy()
    rows=mic_metrics(prediction,data["bounds"].numpy()[cpuindex],data["ops"][cpuindex],
                     data["mask"].numpy()[cpuindex],data["antibiotics"])
    metrics=dict(mode=mode,task="censored_log2_mic",evaluation_subset=subset,smoke=smoke,
        adapted_baseline=mode=="A",protocol=cfg["protocol"],n=len(index),
        metrics=rows,summary={},history=history,units=cfg["labels"]["units"],
        limitation="Censored values scored as bounds, never exact MICs. No S/I/R conversion. Random exact-duplicate-group split is not lineage separation.")
    for name in ["mae_log2_exact","rmse_log2_exact","essential_agreement_exact","censored_bound_violation_rate"]:
        values=[r[name] for r in rows if r[name] is not None]
        metrics["summary"][name]=sum(values)/len(values) if values else None
    save_json(folder/"metrics.json",metrics)
    write_table(folder/"metrics.tsv",[{k:"NA" if v is None else v for k,v in r.items()} for r in rows],list(rows[0]))
    predictions=[dict(isolate_id=data["ids"][i],antibiotic=abx,predicted_log2_mic=float(prediction[j,k]),
        actual_operator=str(data["ops"][i,k]),actual_log2_bound=float(data["bounds"][i,k]),
        label_observed=bool(data["mask"][i,k])) for j,i in enumerate(cpuindex) for k,abx in enumerate(data["antibiotics"])]
    write_table(folder/"predictions.tsv",predictions,["isolate_id","antibiotic","predicted_log2_mic",
        "actual_operator","actual_log2_bound","label_observed"])
    save_json(folder/"complete.json",dict(checksums={p:digest(folder/p) for p in ["best.pt","last.pt","metrics.json","metrics.tsv","predictions.tsv"]}))
    return metrics
