"""Descriptive model labels for reports. Archive IDs and checkpoint keys stay stable."""
from __future__ import annotations

from pathlib import Path

GENOME = "AMR-GNN"
ANNOTATED = f"{GENOME} + AMRFinder"
TOKENS = "SNP/FCGR GCN + AMRFinder + GINE"
LEGACY = {
    "Baseline GNN": "Genomic GNN",
    "Without STRING": "Genomic GNN + AMR/virulence + mutations",
    "Fully combined": "Genomic GNN + AMR/virulence + mutations + STRING",
}
MATCHED = {
    "AMRGNN": GENOME,
    "AMRGNN+AMRFinder": ANNOTATED,
    "AMRGNN+AMRFinder+ESM2": f"{ANNOTATED} + ESM-2",
    "AMRGNN+AMRFinder+SMILES": f"{ANNOTATED} + SMILES CNN",
    "AMRGNN+AMRFinder+ESM2+SMILES": f"{ANNOTATED} + ESM-2 + SMILES CNN",
}
PER_DRUG = {
    "M1": f"{ANNOTATED} (concatenation, width 32)",
    "M2": f"{ANNOTATED} (concatenation, validation-selected width)",
    "M3": f"{ANNOTATED} (gated fusion, validation-selected width)",
    "Scratch": f"{ANNOTATED} (gated fusion, from scratch)",
    "Target-only pretraining": f"{ANNOTATED} + drug ID (target-only pretraining)",
    "Shared M4": f"{ANNOTATED} + drug ID (shared pretraining)",
    "Shared gated M4": f"{ANNOTATED} + drug ID (drug gates during pretraining)",
    "Shared M4 + ESM2": f"{ANNOTATED} + drug ID + ESM-2 (shared pretraining)",
    "Shared M4 + SMILES": f"{ANNOTATED} + drug ID + SMILES CNN (shared pretraining)",
    "Shared M4 + ESM2 + SMILES": f"{ANNOTATED} + drug ID + ESM-2 + SMILES CNN (shared pretraining)",
}
JOINT = {
    "Joint M3": f"{ANNOTATED} (gated fusion, no drug input)",
    "M4": f"{ANNOTATED} + drug ID",
    "M4 + drug gates": f"{ANNOTATED} + drug ID + drug gates",
    "M5": f"{ANNOTATED} + SMILES CNN",
    "M4 + random": f"{ANNOTATED} + drug ID + random vector",
    "M4 + fingerprint": f"{ANNOTATED} + drug ID + ECFP",
    "Fingerprint": f"{ANNOTATED} + ECFP",
    "No drug input": f"{ANNOTATED} (no drug input)",
}
BENCHMARK = {
    "20a_GINE": f"{ANNOTATED} + GINE (concatenation)",
    "20a_ECFP": f"{ANNOTATED} + ECFP (concatenation)",
    "20a_ID": f"{ANNOTATED} + drug ID (concatenation)",
    "20a_FiLM_GINE": f"{ANNOTATED} + GINE + FiLM",
    "20a_FiLM_ECFP": f"{ANNOTATED} + ECFP + FiLM",
    "20a_CrossAttn": f"{TOKENS} + cross-attention",
    "20c_GINE_Skip": f"{ANNOTATED} + GINE + GraphSAGE + skip (similarity edges)",
}
MODES = {"joint": "joint", "cold_drug": "held-out drug", "lodo": "held-out drug",
         "loco": "held-out class", "two_stage": "two-stage"}


def model_name(model_id, run="", *, stage="", encoder="gine", strict=False):
    """Resolve overloaded IDs by runner and mode. Preserve custom variants verbatim."""
    run = Path(run).name
    if model_id in LEGACY:
        return f"{LEGACY[model_id]} [legacy, per drug]"
    if model_id in MATCHED:
        return f"{MATCHED[model_id]} [matched, per drug]"
    if model_id in PER_DRUG:
        return f"{PER_DRUG[model_id]} [per drug]"
    if model_id.startswith("width_") and model_id[6:].isdigit():
        return f"{ANNOTATED} (concatenation, width {model_id[6:]}) [per drug]"
    if model_id in {"AMRFinder", "AMRFinder + SMILES", "Fine-tuned M4", "Shared_M4"}:
        inputs = {"AMRFinder": ANNOTATED, "AMRFinder + SMILES": f"{ANNOTATED} + SMILES CNN",
                  "Fine-tuned M4": f"{ANNOTATED} + drug ID (shared pretraining)",
                  "Shared_M4": f"{ANNOTATED} + drug ID (pretraining)"}[model_id]
        split = "common folds" if run == "m4_transfer_10fold" else "antibiotic-specific folds"
        return f"{inputs} [per drug, {split}]"
    if model_id in JOINT:
        mode = ("two-stage, selected unitigs" if run == "m4_drug_gates_selected_unitigs"
                else MODES.get(stage, "joint"))
        return f"{JOINT[model_id]} [{mode}]"
    if model_id in BENCHMARK:
        label = BENCHMARK[model_id]
        if model_id.startswith("20a_FiLM") and stage not in {"lodo", "loco", "cold_drug"}:
            label += " (ID at evaluation)"
        if model_id == "20a_ID" and stage in {"lodo", "loco", "cold_drug"}:
            label = f"{ANNOTATED} + drug ID (ID disabled at evaluation)"
        return f"{label} [benchmark, {MODES.get(stage, 'joint')}]"
    stem = (model_id
            .removesuffix(" (joint)")
            .removesuffix(" (cold-drug)")
            .removesuffix(" (two-stage)"))
    if model_id.endswith(" (cold-drug)"):
        mode = "held-out drug"
    elif model_id.endswith(" (joint)"):
        mode = "joint"
    elif model_id.endswith(" (two-stage)"):
        mode = "two-stage"
    else:
        mode = MODES.get(stage, "two-stage")
    if stem == "M5":
        return f"{ANNOTATED} + SMILES CNN [{mode}]"
    if stem == "20c_GINE_Skip":
        return f"{ANNOTATED} + GINE + GraphSAGE + skip (similarity edges) [{mode}]"
    if stem == "AMRDrugFiLM":
        structure = "ECFP" if encoder == "fingerprint" else "GINE"
        drug_id = "" if mode == "held-out drug" else " + drug ID"
        return f"{ANNOTATED} + {structure}{drug_id} + FiLM [{mode}]"
    if stem == "AMRDrugCrossAttn":
        return f"{TOKENS} + cross-attention [{mode}]"
    if stem == "AMRHeteroSAGE":
        if mode == "two-stage":
            return f"{ANNOTATED} + GINE + GraphSAGE (similarity edges, no phenotype edges) [{mode}]"
        return f"{ANNOTATED} + GINE + GraphSAGE (similarity and phenotype edges) [{mode}]"
    if stem == "AMRModelC":
        return f"{TOKENS} + GraphSAGE (similarity edges) + cross-attention [{mode}]"
    if strict:
        raise ValueError(f"Missing composition label for {run}/{model_id}")
    return model_id


def named_table(frame, *, run="", stage="", encoder="gine", strict=False):
    """Return a presentation copy with readable names and the original IDs alongside."""
    result = frame.copy()
    for column, source in (("model", "run"), ("baseline", "reference")):
        if column not in result:
            continue
        key = column + "_id"
        if key not in result:
            result.insert(result.columns.get_loc(column) + 1, key, result[column])
        runs = result[source] if source in result else [run] * len(result)
        pairs = list(zip(result[key], runs))
        labels = {pair: model_name(*pair, stage=stage, encoder=encoder, strict=strict)
                  for pair in set(pairs)}
        result[column] = [labels[pair] for pair in pairs]
    return result


def save_named_summary(frame, out, *, stage="", encoder="gine", filename="model_summary.csv"):
    """Export a human-readable copy without changing the tables used for resuming."""
    table = frame if "model" in frame.columns else frame.reset_index()
    named = named_table(table, run=Path(out).name, stage=stage, encoder=encoder)
    named.to_csv(Path(out) / filename, index=False)
    return named
