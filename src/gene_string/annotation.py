"""Versioned annotation/calling with raw evidence retained and explicit failures."""
import concurrent.futures
import csv
import json
import shutil
import time
from pathlib import Path
from urllib.parse import unquote
from .common import *

CALL_FIELDS = ["isolate_id","local_gene_id","local_protein_id","contig","start","end","strand",
    "canonical_gene_id","gene_symbol","category","database","database_accession","identity","coverage",
    "detection_method","status","call_type","evidence_id"]
CDS_FIELDS = ["local_gene_id","local_protein_id","contig","start","end","strand","accessions"]

def cds_mapping(gff, faa):
    protein_rows=list(fasta(faa))
    proteins = {name for name,_ in protein_rows}
    if len(proteins)!=len(protein_rows) or not proteins or any(not seq or set(seq)-set("ABCDEFGHIKLMNPQRSTVWXYZJUO*") for _,seq in protein_rows):
        raise Blocked("Invalid/empty/duplicate amino acid FASTA")
    rows = []
    with open(gff, encoding="utf-8") as f:
        for line in f:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip().split("\t")
            if len(cols)!=9 or cols[2]!="CDS":
                continue
            attrs = dict(item.split("=",1) for item in cols[8].split(";") if "=" in item)
            # Prokka FAA identifiers are the GFF ID; do not substitute gene symbols.
            pid = unquote(attrs.get("ID",""))
            if pid not in proteins:
                raise Blocked(f"GFF CDS identifier has no protein: {pid}")
            rows.append(dict(local_gene_id=pid, local_protein_id=pid, contig=cols[0],
                start=int(cols[3]), end=int(cols[4]), strand=cols[6],
                accessions=unquote(attrs.get("Dbxref",""))))
    if not rows or {r["local_protein_id"] for r in rows} != proteins:
        raise Blocked("FAA/GFF CDS mapping incomplete")
    return rows

def schema_crosswalk(cfg):
    path = cfg["string"].get("schema")
    if not path:
        return {}
    rows = read_table(required(path))
    result = {}
    for row in rows:
        key=(row["database"],row["database_accession"])
        if key in result and result[key]!=row["canonical_gene_id"]:
            raise Blocked(f"Ambiguous canonical schema for {key}")
        result[key]=row["canonical_gene_id"]
    return result

def normalize(isolate, folder, cds, cfg):
    crosswalk = schema_crosswalk(cfg)
    byprotein = {r["local_protein_id"]:r for r in cds}
    calls = []
    def append(row, source, database, accession, symbol, contig, start, end, strand,
               protein, identity, coverage, method, category, mutation=False):
        candidates = []
        if protein in byprotein:
            candidates = [byprotein[protein]]
        elif start and end:
            for item in cds:
                if item["contig"] == contig:
                    overlap=max(0,min(end,item["end"])-max(start,item["start"])+1)
                    # Require >=80% overlap of both CDS and detected region.
                    if overlap/max(end-start+1,item["end"]-item["start"]+1)>=0.8:
                        candidates.append(item)
        local = candidates[0] if len(candidates)==1 else None
        accession = "" if accession in ["-","NA","N/A"] else accession
        canonical = crosswalk.get((database,accession), database+":"+accession) if accession else ""
        call = dict(isolate_id=isolate, local_gene_id=local["local_gene_id"] if local else "",
            local_protein_id=local["local_protein_id"] if local else "",
            contig=contig,start=start,end=end,strand=strand,canonical_gene_id=canonical,
            gene_symbol=symbol,category=category,database=database,database_accession=accession,
            identity=identity,coverage=coverage,detection_method=method,
            status="mutation" if mutation else ("ambiguous_CDS" if len(candidates)>1 else
                   "detected_integrity_unverified"),
            call_type="mutation" if mutation else "gene", evidence_id=str(len(calls)))
        if not canonical and not mutation:
            call["status"]="unresolved_family"
        if not local and not mutation and call["status"]=="detected_integrity_unverified":
            # Keep nucleotide-only evidence, but conservative presence excludes unlocalized calls.
            call["status"]="unlocalized_CDS"
        if "PARTIAL" in method.upper() or "INTERNAL_STOP" in method.upper():
            call["status"]="partial_or_disrupted"
        calls.append(call)
    amr = required(folder/"amrfinder.tsv")
    with amr.open(encoding="utf-8-sig") as f:
        reader=csv.DictReader(f,delimiter="\t")
        if not reader.fieldnames or "Protein identifier" not in reader.fieldnames:
            raise Blocked("Invalid AMRFinder output header")
        for row in reader:
            subtype=row.get("Element subtype","")
            accession=row.get("Accession of closest sequence","")
            database="ncbi"
            if accession in ["","-","NA"] and row.get("HMM id","") not in ["","-","NA"]:
                database,accession="ncbi_hmm",row["HMM id"]
            append(row,"amrfinder",database,accession,
                row.get("Gene symbol",""),row.get("Contig id",""),
                int(row["Start"]) if row.get("Start","").isdigit() else 0,
                int(row["Stop"]) if row.get("Stop","").isdigit() else 0,row.get("Strand",""),
                row.get("Protein identifier",""),
                row.get("% Identity to reference sequence",row.get("% Identity to reference","")),
                row.get("% Coverage of reference sequence",row.get("% Coverage of reference","")),
                "AMRFinder:"+row.get("Method",""),
                row.get("Element type",""), subtype.upper()=="POINT" or row.get("Method","").startswith("POINT"))
    for db in [cfg["databases"]["abricate_amr"],cfg["databases"]["abricate_virulence"]]:
        with required(folder/f"abricate_{db}.tsv").open(encoding="utf-8-sig") as f:
            reader=csv.DictReader(f,delimiter="\t")
            if not reader.fieldnames or "%IDENTITY" not in reader.fieldnames:
                raise Blocked(f"Invalid ABRicate output header for {db}")
            for row in reader:
                append(row,"abricate",db,row.get("ACCESSION",""),row.get("GENE",""),
                    row["SEQUENCE"],int(row["START"]),int(row["END"]),row["STRAND"],"",
                    row["%IDENTITY"],row["%COVERAGE"],"ABRicate:blastn",
                    "VIRULENCE" if db==cfg["databases"]["abricate_virulence"] else "AMR")
    # Every raw observation remains in evidence; one primary gene per CDS.
    # Never collapse separate CDS just because gene symbols match.
    write_table(folder/"gene_evidence.tsv",calls,CALL_FIELDS)
    primary, conflicts = [], []
    grouped={}
    for call in calls:
        if call["call_type"]=="mutation":
            primary.append(call)
            continue
        key=call["local_gene_id"] or f'{call["contig"]}:{call["start"]}:{call["end"]}'
        grouped.setdefault(key,[]).append(call)
    for key,values in grouped.items():
        values.sort(key=lambda r:(not r["detection_method"].startswith("AMRFinder"),r["database_accession"]))
        chosen=values[0].copy()
        chosen["evidence_id"]=",".join(v["evidence_id"] for v in values)
        if len({v["canonical_gene_id"] for v in values})>1:
            conflicts.append(dict(local_gene_id=key,chosen=chosen["canonical_gene_id"],
                candidates=";".join(sorted({v["canonical_gene_id"] for v in values})),
                rule="AMRFinder first, then accession; evidence retained; no additional gene count"))
        primary.append(chosen)
    write_table(folder/"gene_calls.tsv",primary,CALL_FIELDS)
    write_table(folder/"call_conflicts.tsv",conflicts,["local_gene_id","chosen","candidates","rule"])
    return len(primary)

def database_manifest(cfg):
    paths=[required(Path(cfg["databases"]["amrfinder"])/"version.txt")]
    ab=Path(cfg["databases"]["abricate"])
    for name in [cfg["databases"]["abricate_amr"],cfg["databases"]["abricate_virulence"]]:
        paths.append(required(ab/name/"sequences"))
    # Hash all files: database version alone is not sufficient for cache validity.
    dirs=[Path(cfg["databases"]["amrfinder"]),ab/cfg["databases"]["abricate_amr"],
          ab/cfg["databases"]["abricate_virulence"]]
    files=sorted({p for d in dirs for p in d.rglob("*") if p.is_file()})
    return {str(p.resolve()):digest(p) for p in files}

def annotate(cfg, out, limit=12):
    manifest=json.loads(required(out/"source_manifest.json").read_text())
    order=read_table(required(out/"isolate_order.tsv"))
    selected=order[:limit] if limit else order
    env=json.loads(required(out/"environment.json").read_text())
    missing=[n for n in ["prokka","amrfinder","abricate"] if not env["tools"][n]["resolved"]]
    preflight = "Missing executable(s): "+", ".join(missing) if missing else None
    if not preflight:
        if not cfg["databases"]["amrfinder"] or not cfg["databases"]["abricate"]:
            preflight="Pin databases.amrfinder and databases.abricate directories before annotation"
    db=None
    if not preflight:
        try:
            db=database_manifest(cfg)
        except Exception as exc:
            preflight=str(exc)
    rows=[]
    def process(item):
        ident=item["isolate_id"]
        start=time.monotonic()
        status=dict(isolate_id=ident,status="blocked",error="",cache_key="",folder="",seconds=0)
        log=out/"logs"/f"{ident}.log"
        try:
            if preflight:
                raise Blocked(preflight)
            if manifest[ident]["status"]!="success":
                raise Blocked("Invalid genome")
            key=fingerprint(dict(input=manifest[ident]["sha256"],config=cfg,databases=db,
                                 tools=env["tools"],code={p.name:digest(p) for p in Path(__file__).parent.glob("*.py")}))
            folder=out/"isolates"/ident/key
            status.update(cache_key=key,folder=str(folder))
            if (folder/"complete.json").exists():
                complete=json.loads((folder/"complete.json").read_text())
                attempt=Path(complete["attempt"])
                if not all(required(attempt/p) and digest(attempt/p)==h for p,h in complete["outputs"].items()):
                    raise Blocked("Cache checksum mismatch; preserve damaged cache and use new output")
                status["status"]="success"
                status["folder"]=str(attempt)
                status["seconds"]=time.monotonic()-start
                return status
            # Do not overwrite interrupted raw outputs on retries.
            attempt=folder/f"attempt-{time.time_ns()}"
            attempt.mkdir(parents=True)
            genome=manifest[ident]["path"]
            t=cfg["tools"]; threads=str(cfg["threads"]); timeout=cfg["timeout_seconds"]
            annotation=attempt/"annotation"
            prokka_args=[t["prokka"],"--outdir",annotation,"--prefix","annotation","--locustag","KPN",
                "--cpus",threads,"--genus","Klebsiella","--species","pneumoniae"]
            # Retain CDS prediction/translation while optional dedicated callers
            # provide AMR/virulence functions. Default retains the original mode.
            if cfg.get("annotation",{}).get("prokka_noanno",False):
                prokka_args.append("--noanno")
            command([*prokka_args,genome],log,timeout)
            faa=required(annotation/"annotation.faa"); gff=required(annotation/"annotation.gff")
            cds=cds_mapping(gff,faa)
            write_table(attempt/"cds_mapping.tsv",cds,CDS_FIELDS)
            command([t["amrfinder"],"-n",genome,"-p",faa,"-g",gff,"--annotation_format","prokka",
                "--plus","--threads",threads,"--database",cfg["databases"]["amrfinder"],
                "--ident_min",str(cfg["thresholds"].get("amrfinder_identity",-1)),
                "--coverage_min",str(cfg["thresholds"].get("amrfinder_coverage",0.9)),
                "--output",attempt/"amrfinder.tsv"],log,timeout)
            # Species-specific mutation catalogue deliberately disabled until --list_organisms verified.
            for dbname in [cfg["databases"]["abricate_amr"],cfg["databases"]["abricate_virulence"]]:
                command([t["abricate"],"--datadir",cfg["databases"]["abricate"],"--db",dbname,
                    "--threads",threads,"--minid",str(cfg["thresholds"]["identity"]),
                    "--mincov",str(cfg["thresholds"]["coverage"]),genome],log,timeout,
                    stdout=attempt/f"abricate_{dbname}.tsv")
            count=normalize(ident,attempt,cds,cfg)
            # Pointer provides transactional stage success; failed attempt never becomes a cache.
            status.update(status="success",folder=str(attempt))
            outputs={str(p.relative_to(attempt)):digest(p) for p in attempt.rglob("*") if p.is_file()}
            save_json(folder/"complete.json",dict(attempt=str(attempt),calls=count,outputs=outputs,
                input_sha256=manifest[ident]["sha256"]))
        except Exception as exc:
            status.update(error=str(exc))
            log.parent.mkdir(parents=True,exist_ok=True)
            with log.open("a",encoding="utf-8") as f:
                f.write(str(exc)+"\n")
        status["seconds"]=round(time.monotonic()-start,3)
        return status
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        rows=list(pool.map(process,selected))
    selected_ids={r["isolate_id"] for r in rows}
    by_id={r["isolate_id"]:r for r in rows}
    # Every source isolate has an explicit status, including those outside a pilot.
    all_status=[by_id[item["isolate_id"]] if item["isolate_id"] in selected_ids else
        dict(isolate_id=item["isolate_id"],status="not_selected",error="Outside requested pilot cohort",
            cache_key="",folder="",seconds=0) for item in order]
    write_table(out/"processing_status.tsv",all_status,["isolate_id","status","error","cache_key","folder","seconds"])
    successes=sum(r["status"]=="success" for r in rows)
    save_json(out/"annotation_qc.json",dict(selected=len(rows),success=successes,
        failed_or_blocked=len(rows)-successes,not_selected=len(order)-len(rows),
        database_manifest=db,mutation_catalogue_enabled=False,
        coverage_note="AMRFinder Plus and configured ABRicate DB coverage only; absence is not biological proof.",
        workers=cfg["workers"],threads_per_worker=cfg["threads"],
        memory_gb_budget=cfg["memory_gb"],memory_note="Budget advisory; OS/container must enforce hard memory limit."))
    if successes!=len(rows):
        raise Blocked(f"Annotation: {successes}/{len(rows)} success; see processing_status.tsv")
    return rows

def successful_folders(out):
    rows=read_table(required(out/"processing_status.tsv"))
    source=json.loads(required(out/"source_manifest.json").read_text())
    result={}
    for row in rows:
        if row["status"]=="success":
            folder=Path(row["folder"])
            # On resumed runs status may point at the cache root.
            if (folder/"complete.json").exists():
                folder=Path(json.loads((folder/"complete.json").read_text())["attempt"])
            complete_path=folder.parent/"complete.json"
            complete=json.loads(required(complete_path).read_text())
            if Path(complete["attempt"]).resolve()!=folder.resolve():
                raise Blocked("Annotation cache pointer/attempt mismatch")
            if complete.get("input_sha256")!=source[row["isolate_id"]]["sha256"]:
                raise Blocked("Annotation source checksum changed or missing; rerun annotate")
            verify_checksums({str(folder/p):h for p,h in complete["outputs"].items()}, "annotation")
            required(folder/"gene_calls.tsv")
            result[row["isolate_id"]]=folder
    return result
