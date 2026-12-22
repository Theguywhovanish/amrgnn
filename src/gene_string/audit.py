"""Real source inventory, MIC QC, duplicate-aware split and environment."""
import collections
import concurrent.futures
import importlib.util
import json
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path
from .common import *

def probe(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=15, errors="replace")
        return {"argv": argv, "returncode": r.returncode,
                "output": (r.stdout + r.stderr).replace("\x00", "")[:5000]}
    except Exception as exc:
        return {"argv": argv, "error": str(exc)}

def doctor(cfg, out):
    tools = {name: {"configured": exe, "resolved": shutil.which(exe)}
             for name, exe in cfg["tools"].items()}
    for name, value in tools.items():
        if value["resolved"]:
            value["version"] = probe([value["resolved"], "version" if name == "diamond" else "--version"])
            if name=="prokka":
                value["database_listing"]=probe([value["resolved"],"--listdb"])
    results = dict(python=sys.executable, version=sys.version, platform=platform.platform(),
        tools=tools, packages={name: bool(importlib.util.find_spec(name)) for name in
        ["torch", "torch_geometric", "lightning", "pandas", "sklearn", "Bio", "einops", "omegaconf"]},
        probes=[])
    for argv in [["wsl", "-l", "-v"], ["docker", "version", "--format", "{{.Server.Version}}"],
                 ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]]:
        if shutil.which(argv[0]):
            results["probes"].append(probe(argv))
    try:
        import torch
        results["torch"] = dict(version=torch.__version__, cuda=torch.cuda.is_available(),
                               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError as exc:
        results["torch"] = str(exc)
    save_json(out / "environment.json", results)
    return results

def audit(cfg, out, rehash=False):
    source = required(cfg["data_map"])
    rows = read_table(source)
    columns = ["Genome", "SRA ID", "PATRIC ID", "Antibiotic", "Actual MIC", "Predicted MIC"]
    if not rows or any(c not in rows[0] for c in columns):
        raise Blocked("data_map.csv has missing required columns")
    paths = sorted(Path(cfg["genomes"]).glob("*.fna"))
    if not paths:
        raise Blocked("No exact *.fna genome files")
    # Absolute paths and strings throughout; never infer float IDs.
    paths = {p.stem: p.resolve() for p in paths}
    if len(paths) != len(list(Path(cfg["genomes"]).glob("*.fna"))):
        raise Blocked("Duplicate genome IDs")
    cache_path = out / "source_manifest.json"
    old = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    current = {}
    def inspect(item):
        ident, p = item
        stat = p.stat()
        signature = dict(path=str(p), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        previous = old.get(ident, {})
        # Resume checksum of unchanged source files, and expose stat assumption.
        if not rehash and all(previous.get(k) == v for k, v in signature.items()) and previous.get("sha256"):
            return ident, previous
        try:
            return ident, dict(**signature, **genome_info(p), status="success")
        except Exception as exc:
            return ident, dict(**signature, status="error", error=str(exc))
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        for i, (ident, info) in enumerate(pool.map(inspect, paths.items())):
            current[ident] = info
            if (i+1) % 100 == 0:
                print(f"Audited {i+1}/{len(paths)} genomes", flush=True)
    save_json(cache_path, current)
    source_ids = {r["PATRIC ID"].strip() for r in rows}
    missing = sorted(source_ids - paths.keys())
    valid_ids = [i for i in paths if current[i]["status"] == "success"]
    groups = collections.defaultdict(list)
    for ident in valid_ids:
        groups[current[ident]["sequence_sha256"]].append(ident)
    hashes = sorted(groups)
    random.Random(cfg["seed"]).shuffle(hashes)
    n = len(hashes)
    n_train, n_val = int(n * 0.7), int(n * 0.15)
    split = {}
    for idx, h in enumerate(hashes):
        subset = "train" if idx < n_train else "validation" if idx < n_train+n_val else "test"
        for ident in groups[h]:
            split[ident] = subset
    split_doc = dict(seed=cfg["seed"], strategy="random_by_exact_sequence_group",
                     limitation="No lineage assignments available. Related nonidentical strains may cross splits.",
                     source=fingerprint({k: v.get("sequence_sha256") for k,v in current.items()}), assignments=split)
    save_json(out / "split.json", split_doc, immutable=True)
    write_table(out / "isolate_order.tsv",
        [dict(index=j, isolate_id=i, split=split.get(i, "error"),
              sequence_sha256=current[i].get("sequence_sha256", "")) for j,i in enumerate(paths)],
        ["index","isolate_id","split","sequence_sha256"])
    labels, mic_counts, pairs = [], collections.Counter(), collections.defaultdict(list)
    for row in rows:
        ident, abx = row["PATRIC ID"].strip(), row["Antibiotic"].strip()
        p = parse_mic(row["Actual MIC"])
        mic_counts[p["operator"] or p["label_status"]] += 1
        result = dict(isolate_id=ident, antibiotic=abx, genome=row["Genome"], sra_id=row["SRA ID"],
                      source_column="Actual MIC", **p)
        labels.append(result)
        pairs[(ident, abx)].append(result)
    conflicts = []
    for pair, vals in pairs.items():
        unique = {(v["operator"],v["bound"]) for v in vals if v["label_status"]=="valid"}
        if len(unique) > 1:
            conflicts.append(dict(isolate_id=pair[0],antibiotic=pair[1],observations=len(vals)))
            for v in vals:
                v["label_status"] = "conflicting_replicates"
    write_table(out / "labels.tsv", labels, ["isolate_id","antibiotic","genome","sra_id",
        "source_column","raw_mic","operator","bound","log2_bound","label_status"])
    write_table(out / "label_conflicts.tsv", conflicts, ["isolate_id","antibiotic","observations"])
    qc = dict(genomes=len(paths), rows=len(rows), antibiotics=len({r["Antibiotic"] for r in rows}),
        source_ids=len(source_ids), missing_genomes=missing,
        invalid_genomes=[i for i in paths if current[i]["status"]!="success"],
        duplicate_sequence_groups=[v for v in groups.values() if len(v)>1],
        mic_operators=dict(mic_counts), conflicting_pairs=len(conflicts),
        data_map_sha256=digest(source), split_counts=dict(collections.Counter(split.values())),
        actual_mic_provenance=cfg["labels"], predicted_mic_used=False,
        cache_note="Source checksum cache invalidated by path/size/mtime_ns; delete source_manifest.json for full rehash")
    qc["forced_rehash"]=rehash
    coverage=[]
    for abx in sorted({r["antibiotic"] for r in labels}):
        values=[r for r in labels if r["antibiotic"]==abx]
        valid=[r for r in values if r["label_status"]=="valid"]
        observed={r["isolate_id"] for r in valid}
        coverage.append(dict(antibiotic=abx,records=len(values),valid_isolates=len(observed),
            exact=sum(r["operator"]=="=" for r in valid),
            lower_bound=sum(r["operator"] in [">",">="] for r in valid),
            upper_bound=sum(r["operator"] in ["<","<="] for r in valid),
            unsupported_combination=sum(r["label_status"]=="unsupported_combination_mic" for r in values),
            invalid_or_conflicting=sum(r["label_status"] not in ["valid","unsupported_combination_mic"] for r in values),
            train=sum(split.get(i)=="train" for i in observed),
            validation=sum(split.get(i)=="validation" for i in observed),
            test=sum(split.get(i)=="test" for i in observed)))
    write_table(out/"label_qc.tsv",coverage,list(coverage[0]))
    save_json(out / "source_qc.json", qc)
    print(json.dumps({k:qc[k] for k in ["genomes","rows","antibiotics","source_ids","missing_genomes","mic_operators","split_counts"]}), flush=True)
    if missing or qc["invalid_genomes"]:
        raise Blocked("Source QC errors; see source_qc.json")
    return qc
