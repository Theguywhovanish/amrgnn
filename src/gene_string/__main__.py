"""Entry point: python -m gene_string --config conf/gene_string/kpn.json ..."""
import argparse
import json
import sys
import time
from pathlib import Path
from .common import *
from .audit import audit,doctor
from .annotation import annotate
from .string_graph import fetch,map_proteins,build_graph
from .genomic import genomic_stage

def report(cfg,out):
    def load(name,default=None):
        path=out/name
        return json.loads(path.read_text()) if path.exists() else default
    qc=load("source_qc.json",{})
    ann=load("annotation_qc.json",{})
    env=load("environment.json",{})
    stage=load("stage_status.json",{})
    lines=["# KPN gene–STRING execution report","",
        "Only data_map.csv and exact *.fna files are treated as original sources.",
        "No synthetic data is used as pipeline output or scientific evidence.","",
        "## Source QC","",
        f'- Genomes: {qc.get("genomes","pending")}; records: {qc.get("rows","pending")}; antibiotics: {qc.get("antibiotics","pending")}.',
        f'- Missing genome IDs: {qc.get("missing_genomes","pending")}.',
        f'- Invalid FASTA genomes: {len(qc.get("invalid_genomes",[]))}.',
        f'- Exact duplicate sequence groups: {len(qc.get("duplicate_sequence_groups",[]))}.',
        f'- MIC operators: {qc.get("mic_operators",{})}.',
        f'- Conflicting isolate/antibiotic pairs masked: {qc.get("conflicting_pairs","pending")}.',
        f'- Split counts: {qc.get("split_counts",{})}.',
        "- Combination MIC values such as >16/8 are preserved and explicitly masked as unsupported_combination_mic.",
        "- Source MIC units/assay provenance are not established by the supplied column names. Predicted MIC is excluded.",
        "- Split groups exact sequence duplicates; no lineage metadata was found, so this is not a lineage-separated benchmark.","",
        "## Real annotation pilot","",
        f'- Selected: {ann.get("selected",0)}; successful: {ann.get("success",0)}; failed/blocked: {ann.get("failed_or_blocked",0)}; not selected: {ann.get("not_selected","pending")}.',
        "- No missing annotation is converted into an all-zero gene vector.","",
        "## Verification","",
        f'- Unit verification: {load("verification.json", {"status":"not recorded"})}.',
        "- Unit fixtures do not establish success of the real-genome pilot.","",
        "## Stage execution","",
        "| Stage | Status | Details |","|---|---|---|"]
    for name,value in stage.items():
        detail=str(value.get("error",value.get("summary",""))).replace("|","/").replace("\n"," ")[:500]
        lines.append(f'| {name} | {value["status"]} | {detail} |')
    lines+=["","## Existing baseline audit","",
        "- preprocess/Snakefile queries a supplied unitig list using unitig-caller; the list itself is not selected inside this workflow.",
        "- Existing run_full_pipeline.py selects unitigs with phenotype association before its own splits; its derived features cannot be assumed train-only.",
        "- Snippy produces reference-aligned variants. SNP script excludes EFFECT entries containing synonymous_variant and counts alternate allele differences, treating missing calls as reference. This substring rule also excludes missense strings containing non_synonymous_variant if such labels occur; missing calls are not proof of reference alleles.",
        "- FCGR extracts curated reference gene coordinates, k=7 (128 x 128 per region), normalizes k-mer frequencies using the maximum region length and computes Euclidean distances.",
        "- preprocess/utils.py thresholds distances to retain a configured proportion of undirected edges; ties can exceed the requested fraction.",
        "- src/models.py GNNModel has two message-passing stacks with LayerNorm/activation/dropout. Default is two 128-wide GCN layers; its low-rank fusion maps to the prediction output.",
        "- src/utils.py loads per-isolate unitig vectors and two isolate adjacencies. Legacy labels are binary; train/val/test masks are isolate IDs. Legacy BCELoss does not mask per-antibiotic missing targets.",
        "- The new adapter uses both existing GCN stacks and concatenates their final hidden vectors before a new MIC head. A is therefore an adapted MIC baseline, not a direct reproduction of legacy S/I/R results.",
        "- scripts/convert_labels.py and convert_multi_labels.py strip MIC censoring and contain breakpoints without a standard version. Their labels are not accepted as verified targets.",
        "- scripts/generate_string_features.py scans a cohort-wide vocabulary and writes dummy isolate adjacencies; those outputs are not a gene–STRING graph and are not reused.",
        "- No existing derivative is accepted solely because its filename or dimensions look suitable.","",
        "## Environment and limits","",
        f'- Python: {env.get("python","unknown")}.',
        f'- Missing tools: {", ".join(k for k,v in env.get("tools",{}).items() if not v.get("resolved"))}.',
        f'- PyTorch: {env.get("torch",{})}.',
        "- WSL/Docker probe details and dependency availability are in environment.json.",
        "- Memory budget is advisory; set an OS/container limit for hard enforcement. Worker count times per-worker threads bounds requested parallelism.","",
        "## Results and continuation","",
        "- Scientific metrics/checkpoints exist only for experiment stages marked success. No improvement is claimed from blocked runs.",
        "- Review Actual MIC provenance and units; set labels.provenance_reviewed=true and labels.units only with source evidence.",
        "- Install the Linux environment in envs/gene_string.yml; initialize and pin the AMRFinder and ABRicate database directories in config.",
        "- Supply documented external-reference or train-only unitigs and unitig_provenance; do not reuse phenotype-selected whole-cohort features.",
        "- From repository root, run the following commands after resolving blockers:","",
        "~~~bash",
        "export PYTHONPATH=src",
        "python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 12 --smoke",
        "# Full run is gated on a successful real pilot in the same output directory:",
        "python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 0",
        "~~~","",
        "PowerShell (after Linux tools are available in the active execution environment):", "", "~~~powershell",
        '$env:PYTHONPATH = "src"',
        "python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 12 --smoke",
        "python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 0", "~~~", "",
        "Per-antibiotic source label coverage: label_qc.tsv. Integrity chains: mapping_manifest.json and graph_manifest.json.", "",
        "See docs/gene_string.md for formats, provenance, graph semantics and setup commands.",""]
    lines += ["", "## Experiment artifacts", "",
        "| Mode | Evaluation | Isolates | Exact log2 MAE (macro) | Essential agreement (macro) |", "|---|---|---|---|---|"]
    found=False
    for path in sorted((out/"experiments").glob("[ABCD]/*/metrics.json")):
        complete_path=path.parent/"complete.json"
        if not complete_path.exists():
            continue
        complete=json.loads(complete_path.read_text())
        verify_checksums({str(path.parent/p):h for p,h in complete["checksums"].items()}, "experiment report")
        metrics=json.loads(path.read_text())
        summary=metrics["summary"]
        lines.append(f'| {metrics["mode"]} | {metrics["evaluation_subset"]} | {metrics["n"]} | {summary.get("mae_log2_exact")} | {summary.get("essential_agreement_exact")} |')
        found=True
    if not found:
        lines.append("| A/B/C/D | Not run successfully | NA | NA | NA |")
    lines += ["", "Smoke validation metrics, if present, are not test performance. Each experiment directory retains its own cohort/config provenance.", ""]
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    return {"report":str(out/"REPORT.md")}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="conf/gene_string/kpn.json")
    parser.add_argument("--stage",choices=["doctor","audit","fetch","annotate","genomic","map","graph","train","report","all"],default="all")
    parser.add_argument("--limit",type=int,default=12,help="0=full; positive=pilot prefix of fixed isolate order")
    parser.add_argument("--rehash",action="store_true",help="Re-read every source genome instead of trusting stat cache")
    parser.add_argument("--smoke",action="store_true",help="Two training epochs, validation only; never evaluates test")
    parser.add_argument("--mode",choices=list("ABCD"),help="Single experiment; default all four")
    args=parser.parse_args()
    if args.limit<0 or (args.stage=="all" and args.limit!=0 and not 10<=args.limit<=20):
        parser.error("Use 10-20 isolates for pilot; 0 for full")
    cfg=json.loads(Path(args.config).read_text())
    if cfg.get("workers",0)<1 or cfg.get("threads",0)<1 or cfg.get("memory_gb",0)<=0:
        parser.error("workers/threads must be positive integers and memory_gb must be positive")
    if cfg["labels"].get("task")!="censored_log2_mic":
        parser.error("Only censored_log2_mic implemented; S/I/R needs externally verified breakpoint tables")
    out=Path(cfg["output"]);out.mkdir(parents=True,exist_ok=True)
    if out.resolve() in [Path(cfg["genomes"]).resolve(),Path(cfg["data_map"]).resolve().parent]:
        parser.error("Output must be separate from source directories")
    if args.limit==0 and args.stage not in ["audit","doctor","fetch","report"] and not (out/"pilot_success.json").exists():
        raise SystemExit("Full processing requires a successful real pilot; run --limit 12 --smoke first")
    if args.limit==0 and args.stage not in ["audit","doctor","fetch","report"]:
        pilot=json.loads((out/"pilot_success.json").read_text())
        if pilot["config_sha256"]!=fingerprint(cfg) or pilot.get("code_checksums")!={str(p):digest(p) for p in Path("src/gene_string").glob("*.py")} or pilot.get("source_manifest_sha256")!=digest(required(out/"source_manifest.json")) or pilot.get("baseline_dependency_checksums")!={str(p):digest(p) for p in [Path("conf/config.yaml"),Path("src/models.py"),*Path("preprocess").glob("*.py")]}:
            raise SystemExit("Config changed since pilot; rerun real pilot before full processing")
    stages=["doctor","audit","fetch","annotate","genomic","map","graph","train"] if args.stage=="all" else [args.stage]
    status_path=out/"stage_status.json"
    status=json.loads(status_path.read_text()) if status_path.exists() else {}
    implementation={str(p):digest(p) for p in Path("src/gene_string").glob("*.py")}
    run_key=fingerprint(dict(config=cfg,limit=args.limit,smoke=args.smoke,stage=args.stage,
        mode=args.mode,rehash=args.rehash,code_checksums=implementation))
    run_folder=out/"runs"/run_key
    run_folder.mkdir(parents=True,exist_ok=True)
    save_json(run_folder/"config.json",cfg,immutable=True)
    save_json(run_folder/"baseline_config.json",dict(original_config=Path("conf/config.yaml").read_text(),
        original_model_sha256=digest("src/models.py"),original_loader_sha256=digest("src/utils.py"),
        note="Preserved legacy baseline configuration; no claim of reproducibility without original provenance."))
    failures=0;started=time.time()
    for stage in stages:
        begin=time.monotonic()
        targets=list(args.mode) if args.mode else list("ABCD")
        targets=targets if stage=="train" else [None]
        for mode in targets:
            name=stage+("_"+mode if mode else "")
            print(f"[{name}] starting",flush=True)
            try:
                if stage=="doctor": result=doctor(cfg,out)
                elif stage=="audit": result=audit(cfg,out,rehash=args.rehash)
                elif stage=="fetch": result=fetch(cfg,out)
                elif stage=="annotate": result=annotate(cfg,out,args.limit)
                elif stage=="genomic": result=genomic_stage(cfg,out,args.limit)
                elif stage=="map": result=map_proteins(cfg,out)
                elif stage=="graph": result=build_graph(cfg,out)
                elif stage=="train":
                    from .train import experiment
                    result=experiment(cfg,out,mode,args.limit,args.smoke)
                elif stage=="report": result=report(cfg,out)
                status[name]=dict(status="success",seconds=round(time.monotonic()-begin,3),
                    run_key=run_key,limit=args.limit,smoke=args.smoke,
                    summary="Completed with real inputs; see stage artifacts",result=result)
                print(f"[{name}] success",flush=True)
            except Exception as exc:
                failures+=1
                status[name]=dict(status="blocked" if isinstance(exc,(Blocked,FileNotFoundError,ModuleNotFoundError)) else "error",
                    error=str(exc),seconds=round(time.monotonic()-begin,3),run_key=run_key,
                    limit=args.limit,smoke=args.smoke)
                print(f"[{name}] {status[name]['status']}: {exc}",flush=True)
            save_json(status_path,status)
    if args.stage=="all" and args.limit and args.smoke and not failures:
        save_json(out/"pilot_success.json",dict(run_key=run_key,config_sha256=fingerprint(cfg),
            limit=args.limit,completed=time.time(),stages=list(status),
            code_checksums={str(p):digest(p) for p in Path("src/gene_string").glob("*.py")},
            source_manifest_sha256=digest(out/"source_manifest.json"),
            baseline_dependency_checksums={str(p):digest(p) for p in [Path("conf/config.yaml"),Path("src/models.py"),*Path("preprocess").glob("*.py")]}))
    save_json(run_folder/"manifest.json",dict(config=cfg,started=started,finished=time.time(),
        source_qc_sha256=digest(out/"source_qc.json") if (out/"source_qc.json").exists() else None,
        code_checksums={str(p):digest(p) for p in Path("src/gene_string").glob("*.py")},
        stages=status))
    report(cfg,out)
    return 1 if failures else 0

if __name__=="__main__":
    sys.exit(main())
