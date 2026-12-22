# KPN AMR-GNN + gene–STRING

This extension preserves the original source code and raw dataset. It provides an auditable, staged implementation. A blocked stage is not a scientific result.

## Run

From repository root (PowerShell):

~~~powershell
$env:PYTHONPATH = "src"
python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 12 --smoke
# Force a fresh byte/FASTA audit even when file statistics match:
python -m gene_string --config conf/gene_string/kpn.json --stage audit --rehash
python -m gene_string --config conf/gene_string/kpn.json --stage report
# After a successful real pilot, same config:
python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 0
~~~

Linux:

~~~bash
conda env create -f envs/gene_string.yml
conda activate amr-gene-string
export PYTHONPATH=src
# Installed AMRFinder DB download; record actual resolved directory/version:
amrfinder -u
amrfinder --list_organisms
abricate --list
prokka --listdb
# Copy/pin the actual ABRicate database directory and AMRFinder version directory.
# Set databases.amrfinder and databases.abricate to these existing directories.
# Record the solved environment:
conda list --explicit > experiments/gene_string/environment-explicit.txt
python -m gene_string --stage all --limit 12 --smoke
python -m gene_string --stage all --limit 0
~~~

ABRicate's default configured databases are ncbi (AMR) and vfdb (virulence). Their installed sequences and BLAST indices are hashed, not assumed present. Follow the tools' own database installation instructions if these are absent. Pin snapshots rather than updating a running experiment. Prokka is chosen because AMRFinderPlus explicitly supports its annotation format.

The CLI supports doctor, audit, fetch, annotate, genomic, map, graph, train and report. Use --mode A/B/C/D for a single experiment. A positive --limit takes a deterministic prefix of the global isolate order; --limit 0 means full. The audit always inspects the full original cohort. Full dependent processing requires a successful real 10–20-isolate pilot with the same configuration. --smoke limits training to two epochs and evaluates validation only, never test.

Edit paths when moving from Windows to Linux. Defaults use repository-relative paths. No automatic privilege escalation, system installation, Docker startup or WSL repair is performed.

## Architecture

~~~mermaid
flowchart TD
    R["Original .fna genomes"] --> U["Reference or train-selected unitig query"]
    R --> S["Snippy reference alignment"]
    U --> A["Isolate node features"]
    S --> Q["SNP and FCGR isolate graphs"]
    A --> E["Existing dual genomic GCN encoder"]
    Q --> E
    R --> P["Prokka: FAA, GFF, CDS mapping"]
    P --> D["AMRFinderPlus and ABRicate"]
    D --> C["Canonical gene calls and evidence"]
    P --> M["Accession mapping, then amino acid homology"]
    T["Organism-scoped STRING reference"] --> M
    C --> G["Shared gene graph and isolate presence"]
    M --> G
    T --> G
    G --> H["Gene GNN and mean pooling"]
    E --> F["Join embeddings by isolate ID"]
    H --> F
    F --> O["MLP, dropout, masked MIC prediction"]
~~~

The genomic graph nodes are isolates. Gene graph nodes are canonical genes/families. Adjacencies are never concatenated. The adapter reuses src/models.py GNNModel.layers_1/layers_2 and exposes their concatenated hidden states before the legacy prediction layer. Original training entry points remain available unchanged.

## Original sources and audit

Only Dataset/Dataset/data_map.csv and raw_data/*.fna are original. Extension matching is exact: .fna.fm and .fna.1 are excluded. IDs remain strings. Audit checks FASTA headers, nonempty contigs, IUPAC bases, file SHA256 and sequence-content hashes. Sequence duplicates are grouped independently of contig header/order; reverse-complemented/reassembled duplicates and close lineages are not guaranteed detected.

A single 70/15/15 split is made over exact-sequence groups, with seed 222. The split is immutable within an output directory. All antibiotics and all models use it. No lineage metadata is supplied, so this random grouped split cannot claim lineage generalization. Use a new output directory after changing source genomes or split settings.

Actual MIC is parsed as raw text, inequality operator, numeric bound and log2 bound. Predicted MIC never enters labels or features. Identical replicate labels are deduplicated in tensor construction; discordant replicate measurements for a pair are conservatively masked and listed in label_conflicts.tsv. Invalid, zero and missing MICs are masked. Combination MICs such as >16/8 are kept verbatim and explicitly masked as unsupported_combination_mic; no component is silently chosen.

The table does not itself establish MIC units or assay provenance. Experiments are blocked until labels.provenance_reviewed and labels.units are set from real evidence; these are attestations, not automated verification. Add the evidence/source in labels.notes. No fabricated clinical breakpoint or S/I/R conversion is supplied.

## Genomic inputs and leakage

The genomic stage invokes the repository's existing unitig conversion, SNP distance and FCGR scripts; it does not replace them with protein-derived isolate graphs. Supply genomic.unitigs as CSV with a unitig header. Supply genomic.unitig_provenance JSON:

~~~json
{
  "unitigs_sha256": "actual SHA256 of the supplied unitig CSV",
  "selection": "train_only",
  "split_sha256": "actual SHA256 of this output directory's split.json"
}
~~~

For a genuinely external predefined reference vocabulary, use selection=external_reference and document its source in additional fields. This is a provenance declaration that must be supported by the caller's evidence. The extension does not run pyseer feature selection automatically: whole-cohort phenotype-selected unitig lists are unsafe. A missing vetted vocabulary blocks the genomic stage instead of reusing existing selected lists.

The default reference is MGH78578, NC_009648.1; positions are the local curated KPN file, whose source text is retained in data/reference. The genomic stage logs Snippy/unitig-caller, validates outputs and hashes every feature and adjacency. Training reorders both matrices to the identical isolate order and checks their IDs.

This implementation exposes only a transductive protocol. Unlabeled test features/nodes may appear in genomic message passing; test labels are excluded from optimization and model selection. An inductive configuration is rejected because a leakage-safe new-isolate inference procedure has not been implemented. A future inductive implementation must rebuild training-only graphs and specify its inference links.

The adapted A model predicts censored MIC, whereas the legacy code predicts binary AST. Historical legacy scores are not directly comparable. New A/B/C/D use the same labels/split/cohort and loss.

## Annotation and detection

Each immutable attempt retains:
- annotation/annotation.faa: amino acid protein FASTA.
- annotation/annotation.gff: GFF3 annotation (with embedded nucleotide FASTA).
- cds_mapping.tsv: local CDS/protein identifier, contig, 1-based inclusive start/end, strand, external Dbxref accessions.
- amrfinder.tsv and abricate_DATABASE.tsv: raw outputs.
- gene_evidence.tsv: every tool observation.
- gene_calls.tsv: one primary call per annotated CDS, plus separate mutation records.
- call_conflicts.tsv: discordant family/accession evidence and deterministic selection rule.

gene_calls/evidence columns:
isolate_id, local_gene_id, local_protein_id, contig, start, end, strand,
canonical_gene_id, gene_symbol, category, database, database_accession,
identity, coverage, detection_method, status, call_type, evidence_id.

AMRFinderPlus receives nucleotide + protein + GFF with --annotation_format prokka and --plus. AMRFinder uses its curated BLAST identity thresholds (--ident_min=-1) and a configured reference-coverage floor of 90%; its HMM rules remain tool-defined. ABRicate uses 90% identity and 90% coverage. Both settings are explicit in config and logs. The species-specific mutation catalogue is deliberately not enabled until the installed --list_organisms catalogue is checked; mutation-like rows are parsed separately and never counted as gene presence.

AMRFinderPlus can search proteins and nucleotide sequences. ABRicate searches nucleotide against nucleotide databases. STRING fallback searches amino acid against amino acid. Presence is neither expression nor activity. Plus/VFDB cover their curated catalogues; missing calls cannot establish absence of every virulence gene. detected_integrity_unverified is not a claim that a gene is intact. Partial/internal-stop and ambiguous/unlocalized CDS calls are retained as evidence but conservatively excluded from presence.

Nucleotide hits are linked to CDS only when exactly one CDS has >=80% overlap of the larger span. Duplicate observations on that CDS are not counted twice. A reviewed crosswalk can unify database accessions into canonical families. Otherwise canonical IDs use database:accession, never gene symbols. Conflicts on one CDS prioritize AMRFinder, then accession ordering; every competing observation is retained. This may undercount distinct fusions and requires review for such loci.

## STRING and mapping

No existing STRING files were found during the initial inventory. fetch uses only one organism's links/aliases/info/sequences and a small species index, all configured at version 12.0. The selected reference is STRING organism 272620, Klebsiella pneumoniae MGH78578, verified against STRING's organism overview; it is not inferred from a PATRIC ID or species ID 573. The downloaded same-version species index and protein identifiers are validated before mapping.

A trusted reference crosswalk is optional:
canonical_gene_id, database, database_accession, string_id
(tab-separated, explicit accession identity; repeated families may have multiple database accessions).

Only relevant AMR/virulence proteins are queried. Trusted accession-bearing GFF Dbxref values are matched to accession-source STRING aliases first. Local Prokka IDs and gene symbols are not external identifiers. Remaining proteins are queried with DIAMOND sensitive blastp with a configured-memory-derived block size (at most 0.4), retaining all passing candidates rather than only the best hit. Mapping thresholds default to identity >=90%, query coverage >=90%, target coverage >=90%. Coordinates and lengths determine coverage; raw hits and identity/coverage evidence are retained. A unique passing homologue is called clear for projection, but is not asserted to be an orthologue. Multiple passing reference proteins remain ambiguous and do not contribute edges.

Many local proteins may map to one STRING target, but local loci are not canonical families. Different families mapped to a shared reference target remain separate nodes. A family mapping to several targets is ambiguous and omitted from projection. All passing candidates from ambiguous training loci participate in this check: one clear locus cannot hide a paralogous ambiguous locus in the same family. Family-to-reference mappings are learned only from train annotations or the external schema, not test isolates.

The default network is STRING functional association. Set string.network=physical for the corresponding physical links. Neither mode implies gene regulation. An edge is projected only between existing canonical nodes. No STRING neighbors are added without presence measurement. Unmapped/ambiguous genes stay isolated.

An undirected edge is stored once; duplicate evidence uses maximum combined_score; self-loops are removed; weights=combined_score/1000. Default score floor is 700. The encoder supplies a unit self-message and symmetric normalization. All isolates use the same node order and edges. The gene encoder accepts [batch,n_genes,1], applies presence-conditioned learned canonical node embeddings and two weighted graph layers with LayerNorm/dropout, then mean pooling. Batches are independent along the isolate dimension.

## Outputs

Under experiments/gene_string:
- environment.json: actual executable/package/GPU/WSL/Docker probes.
- source_manifest.json, source_qc.json: raw source checksums and observed counts.
- isolate_order.tsv, split.json: shared ID order and grouped split.
- labels.tsv, label_conflicts.tsv: original MIC text, separately normalized censoring operators, targets and errors.
- label_qc.tsv: per-antibiotic exact/bound/combination/missing counts and labeled isolate counts in each split.
- processing_status.tsv, annotation_qc.json: per-isolate completion and missing/error counts.
- nodes.tsv, edges.tsv, node_order.tsv: shared gene graph, index order and confidence.
- protein_string_mapping.tsv, mapping_qc.tsv, mapping_manifest.json: evidence, coverage and reference checksums.
- graph_qc.json: nodes, edges, components, isolated nodes, mapping fraction, shape.
- graph_manifest.json: checksums of graph outputs and all mapping, annotation, split and STRING inputs; verified before training.
- gene_presence.tsv: [all_source_isolates,canonical_genes], with isolate_id as row key. Unprocessed/error rows contain NA, never all zero.
- logs/: per-isolate and stage commands, errors, timing.
- experiments/A-D/HASH/: config/input/code provenance, validation history, best.pt, last.pt, metrics, predictions.
- runs/HASH/: baseline snapshot, exact config and run manifest.
- stage_status.json, REPORT.md: actual completed/blocked stages and continuation.

A=adapted genomic baseline; B=gene GNN; C=concatenated genomic+gene MLP; D=regularized linear model on binary gene presence, fitted with the same censored-MIC loss. The D model is the MIC analogue of a simple presence baseline, not logistic regression for an unverified S/I/R target.

All models use masked interval squared loss in log2 MIC. For exact MIC this is squared error; for an upper/lower bound only predictions violating that bound are penalized. Strict versus nonstrict inequalities remain in labels and violation metrics (continuous loss is identical at a boundary). This loss does not estimate censoring distributions. Metrics per antibiotic include exact-only log2 MAE/RMSE and essential agreement (within one twofold dilution), plus censored-bound violation fraction/distance and observation counts. Undefined metrics are JSON null / TSV NA. A censored bound is never scored as an exact concentration. Summary is a macro average of defined per-antibiotic metrics.

Validation selects epochs; a completed nonsmoke experiment evaluates test once and caches that result. Smoke runs evaluate validation only. Re-running identical completed experiments verifies checksums instead of evaluating test again. Do not tune settings using test outputs.

## Cache and resources

Per-isolate cache keys include source checksum, config, tool versions, database file checksums and extension code. Interrupted attempts remain separate and are not declared successful. Completed Snippy isolates are checksum-validated and resumed within the same genomic run; failed Snippy attempts remain available. Training writes checkpoints to temporary files and atomically replaces best.pt/last.pt. Complete caches are checksum-validated. Genomic artifacts hash their references, selected unitigs, source inputs, split and preprocessing source. Training hashes its code/config/data and retains checkpoints with optimizer and Torch RNG states to resume incomplete runs.

Audit checksum reuse uses size/mtime/path; pass --stage audit --rehash for a fresh read of unchanged-stat files. Mapping verifies annotation output checksums; graph building verifies mapping/reference checksums; training verifies graph inputs and outputs. Config changes require rerunning the relevant producer stages. Run manifest keys include stage/mode, code checksums and rehash choice so a report invocation does not overwrite the all-stage manifest. Split consistency is still checked. workers*threads bounds requested tool parallelism. memory_gb is an advisory scheduling budget; impose an OS/container cap if a hard limit is required. Shared graph storage avoids per-isolate adjacency copies. Isolate annotation and genomic stage execution logs retain failure reasons.

## Verification

~~~bash
PYTHONPATH=src python -m unittest discover -s tests -p test_gene_string.py -v
python -m compileall -q src/gene_string
~~~

Unit tests use tiny mathematical fixtures to test algorithms only; they are not genome preprocessing, training results, or evidence that the real pilot succeeded. A real pilot cannot be reported successful without actual annotation, STRING mapping, alignment and all four training smoke runs.

## Official references

- AMRFinderPlus running/options/GFF compatibility: https://github.com/ncbi/amr/wiki/Running-AMRFinderPlus
- Prokka formats/options: https://github.com/tseemann/prokka
- ABRicate nucleotide search, output and databases: https://github.com/tseemann/abricate
- STRING organism overview (272620): https://string-db.org/organism_overview.html
- STRING downloads/network type: https://string-db.org/cgi/download
- STRING identifier mapping semantics: https://string-db.org/help/faq/
- DIAMOND output fields and search options: https://github.com/bbuchfink/diamond/wiki/3.-Command-line-options

The run report is authoritative about what actually executed in this environment. Documentation of implemented stages is not a claim that missing tools or databases have been run.

## Current execution constraints

The 2026-10-24 Windows attempt can use PyTorch/CUDA, but Linux annotation/alignment tools are absent. Direct WSL execution returns Wsl/E_ACCESSDENIED and Docker API access is denied. Organism-scoped STRING downloads fail DNS resolution. No annotation, STRING graph or A/B/C/D experiment is claimed successful under these conditions. See experiments/gene_string/REPORT.md and logs for the actual run.

To continue in a working Linux shell from this repository:

~~~bash
conda env create -f envs/gene_string.yml
conda activate amr-gene-string
amrfinder -u
amrfinder --list_organisms
abricate --list
export PYTHONPATH=src
# Edit conf/gene_string/kpn.json to pin installed database directories,
# document Actual MIC units/source, and supply a vetted unitig vocabulary/provenance.
python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 12 --smoke
# Run only after the preceding real pilot passes:
python -m gene_string --config conf/gene_string/kpn.json --stage all --limit 0
~~~

The Windows host's successful GPU probe does not establish that WSL is accessible or that its Python has CUDA. Run doctor inside the actual Linux environment. Unit-test fixtures check implementation only and never replace a real-genome smoke run.
