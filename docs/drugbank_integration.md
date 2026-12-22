# DrugBank integration and molecular module

Status checked 2026-12-17. This is an access/integration report, not a DrugBank catalog.

## DrugBank access and licensing

The latest release page identifies release 5.1.22 (2026-06-27). It lists XML, SDF and structure external-link exports containing identifiers and structures, but marks the academic downloads temporarily unavailable. The listed dataset license is CC BY-NC 4.0. The downloads help page documents account-based HTTP Basic authentication. The repository search found no local DrugBank XML/SDF/CSV export or credentials. No attempt was made to authenticate or retrieve licensed data. The OpenAPI documentation page redirects to the current API docs; API data access is subscription/licensing dependent and no API key was found.

Sources: [DrugBank releases](https://go.drugbank.com/releases/latest), [download help](https://go.drugbank.com/releases/help), [API documentation](https://docs.drugbank.com/openapi), [XML reference](https://docs.drugbank.com/xml/).

The existing `drug_smiles/antibiotic_smiles_20_drugs.csv` is a separate, local 20-antibiotic table containing names, PubChem CIDs and SMILES. It has no DrugBank IDs, synonyms, InChI, ChEMBL/ChEBI IDs, release version or source provenance fields. It is not labeled as DrugBank, and this integration does not reclassify it as DrugBank data. Its PubChem identifiers have not yet been cross-checked against PubChem.

**Blocker:** no authorized DrugBank export or usable licensed API access is available in this workspace. Therefore a DrugBank metadata catalog and DrugBank validation report cannot be populated without fabricating or misattributing records. The schema and ingestion code are ready for a user-supplied authorized export.

## Data module and provenance policy

`src/chemistry/drugbank_loader.py` reads local XML and structure-link CSV files only. It does not perform network calls. Preserve the source export in a local-only data directory and keep it out of version control. Derived rows include release/schema version, source path, and retrieval date. Unknown fields remain empty. `src/chemistry/structure_validation.py` retains original values and appends RDKit parse status, isomeric canonical SMILES, InChIKey, formula, molecular weight and duplicate-group annotation. It does not strip salts, split mixtures, neutralize structures, or remove stereochemistry. Multiple disconnected components remain intact. Independent identifier cross-checking is a separate future step and must record the database, identifier, response date and match status.

The checked environment does not have RDKit installed (`rdkit` import unavailable). Thus the validator is implemented but has not been run on the local 20-drug file; no validation counts are claimed. Install RDKit in the project environment before processing. The GINE module depends on PyTorch Geometric, which is installed in the current virtual environment.

## Existing M4/M5 artifact verification

The supplied M4/M5 figures match the saved aggregate tables in `experiments/m4_joint_id/overall.csv` and `experiments/m5_joint_smiles/overall.csv` to the displayed precision. The M5 experiment also contains `paired_folds.csv`, which carries M4, M5 and fold-level deltas for the common drug/fold evaluation. A subsequent paired rerun is present under `experiments/m4_joint_id_10fold_rerun` and `experiments/m5_joint_smiles_10fold_rerun`; those aggregates differ slightly, so the stated table corresponds to the original saved run, not that rerun. No historical artifact was modified.

| Metric | M4 saved | M5 saved | M5 − M4 |
|---|---:|---:|---:|
| AUROC | 0.899727 | 0.871281 | −0.028446 |
| Balanced accuracy | 0.830255 | 0.802842 | −0.027413 |
| Resistant F1 | 0.850254 | 0.818390 | −0.031864 |
| MCC | 0.578224 | 0.524283 | −0.053941 |
| VME | 0.121016 | 0.160180 | +0.039165 |
| ME | 0.218474 | 0.234136 | +0.015662 |

M5 did not improve the drug-ID baseline on these reported metrics.

## Molecular encoder audit

The repository does **not** contain an existing GINE–SMILES encoder. M5 is implemented in `scripts/train_joint_smiles.py` as a character-level CNN over padded SMILES tokens. Its learned layers are an embedding (24 channels), Conv1d 24→48 (kernel 3), Conv1d 48→32 (kernel 5), ReLU activations and adaptive max pooling. The resulting 32-vector is concatenated with a 32-vector genomic embedding and passed to a LayerNorm(64) → Linear(64,32) → ReLU → Dropout(0.25) → Linear(32,1) head. The M5 script initializes these weights randomly; no molecular pretraining is loaded. The embedding vocabulary is constructed from the SMILES strings at runtime. M5's molecular encoder is not graph-based and has no atom/bond feature schema.

The new `src/chemistry/molecular_encoder.py` is an independent GINE implementation. Atom inputs are atomic number (0–118) and RDKit chirality tag. Directed bonds have categorical bond type, stereo, conjugation and ring membership. Three GINEConv layers use trainable two-linear-layer MLPs and BatchNorm; each layer has 128 hidden units by default. Readout concatenates global mean and max pooling, yielding a 256-dimensional vector. Embeddings are randomly initialized; there is no pretrained checkpoint. The callable interface is `smiles_to_graph(smiles)` followed by `MolecularEncoder()(PyG Data or Batch)`. The core encoder has 118,275 trainable parameters at defaults (including atom/bond embeddings, GINE MLPs, epsilon and BatchNorm parameters; runtime `parameter_count()` is authoritative). This module is independent from the pathogen resistance model.

For comparison, the existing M5 character-CNN molecular branch has 11,696 trainable parameters for the six-drug vocabulary used in its saved experiment; this count is specific to that input vocabulary. Its joint classifier adds a separate 2,241-parameter output head, not including the genomic branch.

```mermaid
flowchart LR
    S[SMILES] --> R[RDKit molecule]
    R --> A[Atom and bond categories]
    A --> G[3 GINE message passing layers]
    G --> P[Mean and max pooling]
    P --> E[256 dimensional embedding]
```

The current benchmark is **blocked**, not a failed model result: no MoleculeNet dataset is present in the repository and RDKit is unavailable. The local 20-antibiotic table has no general molecular-property targets, so it cannot support ESOL/FreeSolv/Tox21 evaluation. Running against it would be an invalid benchmark. No model scores, parameter/runtime comparisons, or uncertainty intervals are claimed. To complete the benchmark, supply an authorized/public MoleculeNet dataset (for regression, ESOL or FreeSolv), install RDKit, and run matched, fixed splits across GINE, Morgan fingerprints, RDKit descriptors and the existing character-CNN representation. Keep target labels out of every input feature; compute descriptors only from structures. Report repeated-seed variation and wall time, and do not interpret the molecular property task as protein–drug interaction evidence or AMR validation.

## Reproduction

1. Install a compatible RDKit build and the repository's PyTorch/PyTorch Geometric dependencies.
2. Place only licensed DrugBank exports in an ignored local data directory; do not commit the source files or API secrets.
3. Run the local XML/CSV loader and write a derived metadata table with release version and retrieval date.
4. Run `validate_catalog(input.csv, output.csv, report.json)`; review ambiguous salts, mixtures and duplicate groups rather than silently altering the structures.
5. Supply a benchmark CSV with `smiles` and a single measured target column. Apply one shared split definition to every representation and store results in a new experiment directory. Do not write to historical M4/M5 folders.

## Remaining issues

- DrugBank academic download pause and absent licensed local export block the actual DrugBank catalog.
- RDKit is absent; validator and GINE molecule construction could not be executed here.
- No general molecular-property benchmark dataset is available locally; benchmark scores and uncertainty remain unmeasured.
- Public identifier cross-validation for the repository's PubChem CID/SMILES rows remains outstanding.
- GINE architecture is newly implemented, not an audit of a pre-existing GINE checkpoint.
