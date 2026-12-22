"""Organism-scoped STRING prior, conservative protein mapping, shared gene graph."""
import collections
import json
import shutil
import urllib.request
from pathlib import Path
from .common import *
from .annotation import successful_folders

KINDS={"links":"txt","aliases":"txt","info":"txt","sequences":"fa"}

def string_paths(cfg):
    s=cfg["string"]; base=Path(s["directory"])
    return {k:base/f'{s["organism"]}.protein.{"physical.links" if k=="links" and s["network"]=="physical" else k}.v{s["version"]}.{ext}.gz'
            for k,ext in KINDS.items()}

def fetch(cfg,out):
    s=cfg["string"]
    if s["network"] not in ["functional","physical"]:
        raise Blocked("STRING network must be functional or physical")
    base=Path(s["directory"]); base.mkdir(parents=True,exist_ok=True)
    files=string_paths(cfg)
    species=base/f'species.v{s["version"]}.txt'
    urls={species:f'https://stringdb-static.org/download/species.v{s["version"]}.txt'}
    for kind,path in files.items():
        group="protein.physical.links" if kind=="links" and s["network"]=="physical" else "protein."+kind
        urls[path]=f'https://stringdb-static.org/download/{group}.v{s["version"]}/{path.name}'
    status=[]
    for path,url in urls.items():
        item=dict(path=str(path),url=url,status="cached",error="")
        try:
            if not path.exists():
                tmp=path.with_suffix(path.suffix+".part")
                with urllib.request.urlopen(url,timeout=30) as response, tmp.open("wb") as f:
                    shutil.copyfileobj(response,f)
                if not tmp.stat().st_size:
                    raise Blocked("Empty download")
                tmp.rename(path)
            required(path)
            item["sha256"]=digest(path)
            if path.suffix==".gz":
                with open_text(path) as f:
                    if not f.readline():
                        raise Blocked("Empty gzip contents")
        except Exception as exc:
            item.update(status="blocked",error=str(exc))
        status.append(item)
    save_json(out/"string_download.json",status)
    errors=[r["error"] for r in status if r["status"]=="blocked"]
    if errors:
        raise Blocked("STRING download failed: "+errors[0]+"; see string_download.json")
    validate_string(cfg)
    return status

def validate_string(cfg):
    s=cfg["string"]; files=string_paths(cfg)
    for p in files.values():
        required(p)
    species=required(Path(s["directory"])/f'species.v{s["version"]}.txt')
    with open_text(species) as f:
        matched=[line for line in f if line.split("\t")[0].strip()==s["organism"]]
    if len(matched)!=1 or "Klebsiella pneumoniae" not in matched[0]:
        raise Blocked("STRING organism taxonomy not verified as KPN in same-version species index")
    prefix=s["organism"]+"."
    with open_text(files["info"]) as f:
        header=f.readline()
        if "protein" not in header:
            raise Blocked("Malformed STRING info")
        ids={line.split("\t")[0] for line in f if line.strip()}
    seqids={i for i,_ in fasta(files["sequences"])}
    if not ids or not seqids or not all(i.startswith(prefix) for i in ids|seqids) or not seqids.issubset(ids):
        raise Blocked("STRING info/sequences organism or identifiers mismatch")
    return files,ids

def map_proteins(cfg,out):
    files,string_ids=validate_string(cfg)
    folders=successful_folders(out)
    if not folders:
        raise Blocked("No successful real annotations to map")
    # Aliases restricted to accession-bearing sources; symbol/name aliases never qualify.
    aliases=collections.defaultdict(set)
    with open_text(files["aliases"]) as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols=line.rstrip().split("\t")
            if len(cols)!=3:
                continue
            target,alias,source=cols
            if target in string_ids and any(tag in source.lower() for tag in ["uniprot_ac","refseq","protein_id","ensembl_protein"]):
                aliases[alias].add(target)
    queries,meta,results={}, {}, []
    for ident,folder in folders.items():
        selected={r["local_protein_id"] for r in read_table(folder/"gene_calls.tsv")
                  if r["call_type"]=="gene" and r["category"].upper() in ["AMR","VIRULENCE"] and r["local_protein_id"]}
        seqs={p:s for p,s in fasta(folder/"annotation"/"annotation.faa") if p in selected}
        cds=[r for r in read_table(folder/"cds_mapping.tsv") if r["local_protein_id"] in selected]
        for row in cds:
            pid=row["local_protein_id"]; q=ident+"|"+pid
            queries[q]=seqs[pid]; meta[q]=dict(isolate_id=ident,local_protein_id=pid)
            trusted=set()
            for token in row["accessions"].split(","):
                if ":" in token:
                    namespace,accession=token.split(":",1)
                    if namespace.lower() in ["refseq","uniprotkb","uniprotkb/swiss-prot","uniprotkb/trembl","protein_id"]:
                        trusted.update(aliases.get(accession,set()))
            # Locally generated Prokka CDS IDs are not trusted external STRING IDs.
            if trusted:
                for target in sorted(trusted):
                    results.append(dict(**meta[q],string_id=target,identity="",query_coverage="",target_coverage="",
                        evidence="trusted_accession_alias",status="clear" if len(trusted)==1 else "ambiguous"))
    known={(r["isolate_id"],r["local_protein_id"]) for r in results}
    pending={q:s for q,s in queries.items() if (meta[q]["isolate_id"],meta[q]["local_protein_id"]) not in known}
    folder=out/"protein_mapping";folder.mkdir(parents=True,exist_ok=True)
    from .audit import probe
    tool_version=probe([cfg["tools"]["diamond"],"version"]) if shutil.which(cfg["tools"]["diamond"]) else None
    signature=fingerprint(dict(queries=pending,references={str(p):digest(p) for p in files.values()},
        threshold=cfg["thresholds"],memory_gb=cfg["memory_gb"],tool=cfg["tools"]["diamond"],version=tool_version,code=digest(__file__)))
    work=folder/signature; work.mkdir(exist_ok=True)
    if pending:
        exe=shutil.which(cfg["tools"]["diamond"])
        if not exe:
            raise Blocked("DIAMOND missing for amino-acid fallback; mapping not declared complete")
        query=work/"queries.faa"
        query.write_text("".join(">"+q+"\n"+seq+"\n" for q,seq in pending.items()),encoding="utf-8")
        ref=work/"reference.faa"
        if not ref.exists():
            ref.write_text("".join(">"+q+"\n"+seq+"\n" for q,seq in fasta(files["sequences"])),encoding="utf-8")
        db=work/"reference"
        hits=work/"hits.tsv"
        complete=work/"diamond_complete.json"
        cached=False
        if complete.exists() and hits.exists():
            doc=json.loads(complete.read_text())
            cached=doc.get("signature")==signature and doc.get("hits_sha256")==digest(hits)
            if not cached:
                raise Blocked("DIAMOND cache checksum mismatch; use a new output directory")
        if not cached:
            command([exe,"makedb","--in",ref,"--db",db],out/"logs"/"diamond.log",cfg["timeout_seconds"])
            hits=work/"hits.tsv"
            command([exe,"blastp","--query",query,"--db",db,"--out",hits,"--threads",str(cfg["threads"]),
                "--sensitive","--block-size",str(max(0.05,min(0.4,cfg["memory_gb"]/8))),
                "--max-target-seqs","0","--max-hsps","1","--outfmt","6","qseqid","sseqid","pident",
                "qstart","qend","qlen","sstart","send","slen","bitscore","evalue"],
                out/"logs"/"diamond.log",cfg["timeout_seconds"])
            if not hits.exists():
                raise Blocked("DIAMOND output missing")
            save_json(complete,dict(signature=signature,hits_sha256=digest(hits)))
        if not hits.exists():
            raise Blocked("DIAMOND did not produce a result file")
        passing=collections.defaultdict(list)
        with hits.open() as f:
            for line in f:
                q,target,identity,qs,qe,ql,ss,se,sl,score,evalue=line.rstrip().split("\t")
                identity=float(identity); qc=100*(abs(int(qe)-int(qs))+1)/int(ql);tc=100*(abs(int(se)-int(ss))+1)/int(sl)
                threshold=cfg["thresholds"]
                if target not in string_ids:
                    raise Blocked("DIAMOND target outside STRING reference")
                if identity>=threshold["string_identity"] and qc>=threshold["string_query_coverage"] and tc>=threshold["string_target_coverage"]:
                    passing[q].append(dict(**meta[q],string_id=target,identity=identity,query_coverage=qc,
                        target_coverage=tc,evidence="amino_acid_homology_not_orthology",status=""))
        for q in pending:
            vals=passing[q]; targets={v["string_id"] for v in vals}
            if not vals:
                results.append(dict(**meta[q],string_id="",identity="",query_coverage="",target_coverage="",
                    evidence="no_threshold_passing_hit",status="unmapped"))
            else:
                for row in vals:
                    row["status"]="clear" if len(targets)==1 else "ambiguous"
                    results.append(row)
    fields=["isolate_id","local_protein_id","string_id","identity","query_coverage","target_coverage","evidence","status"]
    write_table(out/"protein_string_mapping.tsv",results,fields)
    counts=collections.Counter({(r["isolate_id"],r["local_protein_id"]):r["status"] for r in results}.values())
    write_table(out/"mapping_qc.tsv",[dict(status=k,count=v) for k,v in counts.items()],["status","count"])
    save_json(out/"mapping_manifest.json",dict(reference_checksums={str(p):digest(p) for p in files.values()},
        annotation_checksums={str(f/p):digest(f/p) for f in folders.values()
            for p in ["gene_calls.tsv","cds_mapping.tsv","annotation/annotation.faa"]},
        source_manifest_sha256=digest(out/"source_manifest.json"),
        config=cfg["string"],thresholds=cfg["thresholds"],
        protein_mapping_sha256=digest(out/"protein_string_mapping.tsv"),
        notes="Unique threshold-passing homologues are projected conservatively; orthology is not established. Ambiguous candidates excluded from edges."))
    return counts

def build_graph(cfg,out):
    files,string_ids=validate_string(cfg)
    mapping_manifest=json.loads(required(out/"mapping_manifest.json").read_text())
    verify_checksums(mapping_manifest.get("reference_checksums"), "STRING reference")
    verify_checksums(mapping_manifest.get("annotation_checksums"), "mapped annotation")
    if mapping_manifest.get("config")!=cfg["string"] or mapping_manifest.get("thresholds")!=cfg["thresholds"]:
        raise Blocked("Mapping config/thresholds changed; rerun map")
    if mapping_manifest.get("source_manifest_sha256")!=digest(required(out/"source_manifest.json")):
        raise Blocked("Mapped source cohort changed; rerun annotate and map")
    if mapping_manifest.get("protein_mapping_sha256")!=digest(required(out/"protein_string_mapping.tsv")):
        raise Blocked("Protein mapping checksum mismatch; rerun map")
    if mapping_manifest["reference_checksums"]!={str(p):digest(p) for p in files.values()}:
        raise Blocked("Mapping used a different STRING reference; rerun map")
    folders=successful_folders(out)
    current_annotations={str(f/p):digest(f/p) for f in folders.values()
        for p in ["gene_calls.tsv","cds_mapping.tsv","annotation/annotation.faa"]}
    if mapping_manifest["annotation_checksums"]!=current_annotations:
        raise Blocked("Current annotation attempts differ from mapped annotations; rerun map")
    order=read_table(required(out/"isolate_order.tsv"))
    split=json.loads(required(out/"split.json").read_text())["assignments"]
    mapping=read_table(required(out/"protein_string_mapping.tsv"))
    m=collections.defaultdict(set)
    for row in mapping:
        if row["status"] in ["clear","ambiguous"] and row["string_id"]:
            if row["string_id"] not in string_ids:
                raise Blocked("Mapped protein outside configured STRING organism")
            # Preserve ALL candidates, including ambiguous loci of the same family.
            m[(row["isolate_id"],row["local_protein_id"])].add(row["string_id"])
    calls={i:read_table(f/"gene_calls.tsv") for i,f in folders.items()}
    def accepted(r):
        return r["call_type"]=="gene" and r["status"]=="detected_integrity_unverified" and r["category"].upper() in ["AMR","VIRULENCE"]
    train_calls=[r for i,rows in calls.items() if split[i]=="train" for r in rows if accepted(r)]
    schema=cfg["string"].get("schema")
    nodes=sorted({r["canonical_gene_id"] for r in read_table(schema)}) if schema else sorted({r["canonical_gene_id"] for r in train_calls})
    if not nodes:
        raise Blocked("No AMR/virulence node vocabulary in reference schema or successfully processed TRAIN isolates")
    targets=collections.defaultdict(set)
    # Never infer family-to-STRING mappings from held-out isolates.
    for row in train_calls:
        if row["canonical_gene_id"] in nodes:
            targets[row["canonical_gene_id"]].update(m[(row["isolate_id"],row["local_protein_id"])])
    if schema:
        for row in read_table(schema):
            if row.get("string_id"):
                if row["string_id"] not in string_ids:
                    raise Blocked("Schema protein outside configured STRING organism")
                targets[row["canonical_gene_id"]].add(row["string_id"])
    reverse=collections.defaultdict(set)
    for gene,vals in targets.items():
        if len(vals)==1:
            reverse[next(iter(vals))].add(gene)
    edges={}
    with open_text(files["links"]) as f:
        header=f.readline().split()
        if not {"protein1","protein2","combined_score"}.issubset(header):
            raise Blocked("Malformed STRING links header")
        for line in f:
            row=dict(zip(header,line.split()))
            score=int(row["combined_score"])
            if not 0<=score<=1000 or any(row[k] not in string_ids for k in ["protein1","protein2"]):
                raise Blocked("Invalid STRING edge score or organism identifier")
            if score<cfg["thresholds"]["string_score"]:
                continue
            for a in reverse[row["protein1"]]:
                for b in reverse[row["protein2"]]:
                    if a!=b:
                        pair=tuple(sorted([a,b]))
                        edges[pair]=max(edges.get(pair,0),score)
    # Collapsing multiple proteins into canonical genes: retain maximum STRING confidence,
    # remove self loops, preserve one undirected row; GNN adds self messages explicitly.
    edge_rows=[dict(source=a,target=b,combined_score=s,weight=s/1000) for (a,b),s in sorted(edges.items())]
    write_table(out/"edges.tsv",edge_rows,["source","target","combined_score","weight"])
    node_rows=[dict(index=j,canonical_gene_id=n,string_ids=";".join(sorted(targets[n])),
        mapping_status="clear" if len(targets[n])==1 else "ambiguous" if targets[n] else "unmapped") for j,n in enumerate(nodes)]
    write_table(out/"nodes.tsv",node_rows,["index","canonical_gene_id","string_ids","mapping_status"])
    write_table(out/"node_order.tsv",[dict(index=j,canonical_gene_id=n) for j,n in enumerate(nodes)],["index","canonical_gene_id"])
    presence=[]
    for row in order:
        ident=row["isolate_id"]
        vector={n:"NA" for n in nodes}
        if ident in calls:
            vector={n:0 for n in nodes}
            for call in calls[ident]:
                if accepted(call) and call["canonical_gene_id"] in vector:
                    vector[call["canonical_gene_id"]]=1
        presence.append(dict(isolate_id=ident,**vector))
    write_table(out/"gene_presence.tsv",presence,["isolate_id",*nodes])
    adj={n:set() for n in nodes}
    for a,b in edges:
        adj[a].add(b);adj[b].add(a)
    seen=set();components=[]
    for n in nodes:
        if n in seen:
            continue
        stack=[n];seen.add(n);size=0
        while stack:
            u=stack.pop();size+=1
            for v in adj[u]-seen:
                seen.add(v);stack.append(v)
        components.append(size)
    qc=dict(nodes=len(nodes),edges=len(edges),connected_components=len(components),
        component_sizes=sorted(components,reverse=True),isolated_nodes=sum(not adj[n] for n in nodes),
        mapping_counts=dict(collections.Counter(r["mapping_status"] for r in node_rows)),
        mapped_fraction=sum(r["mapping_status"]=="clear" for r in node_rows)/len(nodes),
        presence_shape=[len(order),len(nodes)],processed_isolates=len(calls),
        missing_rows=len(order)-len(calls),vocabulary="external_schema" if schema else "train_only",
        protocol=cfg["protocol"],network=cfg["string"]["network"],self_loops="removed; encoder self-message",
        duplicate_edges="max combined_score",score_normalization="combined_score / 1000",
        meaning="functional association; not regulatory interaction or expression")
    save_json(out/"graph_qc.json",qc)
    artifacts=["nodes.tsv","edges.tsv","node_order.tsv","gene_presence.tsv","graph_qc.json"]
    inputs=["protein_string_mapping.tsv","mapping_manifest.json","split.json","isolate_order.tsv","source_manifest.json"]
    upstream={str(out/p):digest(out/p) for p in inputs}
    upstream.update(mapping_manifest["annotation_checksums"])
    upstream.update(mapping_manifest["reference_checksums"])
    if schema:
        upstream[str(Path(schema))]=digest(schema)
    save_json(out/"graph_manifest.json",dict(config=cfg, input_checksums=upstream,
        output_checksums={str(out/p):digest(out/p) for p in artifacts},
        code_sha256=digest(__file__)))
    return qc
