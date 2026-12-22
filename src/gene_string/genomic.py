"""Invoke existing genomic preprocessing without trusting unproven derived files."""
import json
import shutil
import sys
import time
from pathlib import Path
from .common import *

def genomic_stage(cfg,out,limit=12):
    if cfg["protocol"]!="transductive":
        raise Blocked("Current genomic adapter implements transductive evaluation only; inductive training/inference not implemented")
    snippy=cfg["tools"].get("snippy","snippy")
    unitig_caller=cfg["tools"].get("unitig_caller","unitig-caller")
    for exe in [snippy,unitig_caller]:
        if not shutil.which(exe):
            raise Blocked(f"Missing genomic executable: {exe}")
    from .audit import probe
    versions={e:probe([e,"--version"]) for e in [snippy,unitig_caller]}
    g=cfg["genomic"]
    unitigs=required(g["unitigs"])
    provenance=required(g.get("unitig_provenance"))
    p=json.loads(provenance.read_text())
    split_hash=digest(required(out/"split.json"))
    if p.get("unitigs_sha256")!=digest(unitigs) or not (
        p.get("selection")=="external_reference" or
        (p.get("selection")=="train_only" and p.get("split_sha256")==split_hash)):
        raise Blocked("Unitig selection must be documented external reference or selected using this TRAIN split only")
    ref=required(g["reference"]);positions=required(g["positions"])
    order=read_table(required(out/"isolate_order.tsv"))
    order=order[:limit] if limit else order
    ids=[r["isolate_id"] for r in order]
    manifest=json.loads(required(out/"source_manifest.json").read_text())
    key=fingerprint(dict(genomes={i:manifest[i]["sha256"] for i in ids},config=cfg,
        versions=versions,implementation_sha256=digest(__file__),unitig_provenance_sha256=digest(provenance),
        reference=digest(ref),positions=digest(positions),unitigs=digest(unitigs),
        split_sha256=split_hash,code={str(p):digest(p) for p in Path("preprocess").glob("*.py")}))
    base=out/"genomic"/key
    if (base/"ready.json").exists():
        ready=json.loads((base/"ready.json").read_text())
        if all(digest(required(p))==h for p,h in ready["checksums"].items()):
            save_json(out/"genomic_ready.json",ready)
            return ready
        raise Blocked("Genomic cache checksum mismatch; use new output directory")
    base.mkdir(parents=True,exist_ok=True)
    # Cache completed Snippy isolates even if a later isolate/stage is interrupted.
    variants=base/"variants";variants.mkdir(exist_ok=True)
    for ident in ids:
        cached=variants/ident
        done=cached/"complete.json"
        if done.exists():
            complete=json.loads(done.read_text())
            verify_checksums(complete["checksums"], "Snippy isolate")
            continue
        attempt=base/f"snippy-{ident}-{time.time_ns()}"
        command([snippy,"--cpus",str(cfg["threads"]),"--outdir",attempt,
            "--ref",ref.resolve(),"--contigs",manifest[ident]["path"],"--cleanup"],
            out/"logs"/f"{ident}.genomic.log",cfg["timeout_seconds"])
        products=[required(attempt/name) for name in ["snps.tab","snps.aligned.fa"]]
        cached.mkdir(exist_ok=True)
        for source in products:
            shutil.copyfile(source,cached/source.name)
        save_json(done,dict(attempt=str(attempt),source_sha256=manifest[ident]["sha256"],
            checksums={str(cached/p.name):digest(cached/p.name) for p in products}))
    work=base/f"attempt-{time.time_ns()}";work.mkdir()
    refs=work/"strain_list.txt"
    refs.write_text("".join(manifest[i]["path"]+"\n" for i in ids),encoding="utf-8")
    selected=read_table(unitigs)
    if not selected or "unitig" not in selected[0]:
        raise Blocked("unitig_list must be CSV with header unitig")
    lower=work/"unitig_list.lower.txt"
    lower.write_text("".join(r["unitig"].lower()+"\n" for r in selected),encoding="utf-8")
    calls=work/"unitig_calls"
    command([unitig_caller,"--simple","--refs",refs.resolve(),"--unitigs",lower.resolve(),
        "--pyseer","--out",calls.resolve()],out/"logs"/"unitigs.log",cfg["timeout_seconds"])
    feats=work/"features"
    command([sys.executable,"preprocess/convert_unitig_to_node_features.py",
        "--unitig_query_results",str(calls)+".pyseer","--unitig_list",unitigs.resolve(),
        "--isolate_ids",",".join(ids),"--outdir",feats],out/"logs"/"unitigs.log",cfg["timeout_seconds"])
    a=work/"snps_adj_matrix.csv";b=work/"fcgr_adj_matrix.csv"
    command([sys.executable,"preprocess/compute_snp_distance_matrix.py","--vcf_dir",variants,
        "--keep_proportion",str(g["keep_proportion"]),"--out_fp",a],
        out/"logs"/"snp.log",cfg["timeout_seconds"])
    command([sys.executable,"preprocess/compute_fcgr_distance_matrix.py",
        "--aligned_assembly_dir",variants,"--position_file",positions.resolve(),"--kmer_size",str(g["k"]),
        "--contig_id",g.get("contig_id","NC_009648.1"),"--keep_proportion",str(g["keep_proportion"]),
        "--output",b],out/"logs"/"fcgr.log",cfg["timeout_seconds"])
    paths=[required(feats/f"{i}.pt") for i in ids]+[required(a),required(b)]
    ready=dict(feature_type="unitig_presence",features=str(feats),adjacency_1=str(a),adjacency_2=str(b),
        isolate_ids=ids,protocol=cfg["protocol"],split_sha256=split_hash,
        source_sha256={i:manifest[i]["sha256"] for i in ids},unitig_provenance=p,
        checksums={str(f):digest(f) for f in paths},cache_key=key,
        tool_versions=versions,config_sha256=fingerprint(cfg),
        preprocessing_checksums={str(p):digest(p) for p in Path("preprocess").glob("*.py")})
    save_json(base/"ready.json",ready)
    save_json(out/"genomic_ready.json",ready)
    return ready
