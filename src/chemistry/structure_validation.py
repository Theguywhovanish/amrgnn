"""RDKit validation and non-destructive structure annotations."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
from collections import defaultdict
from pathlib import Path


def validate_catalog(input_csv: str | Path, output_csv: str | Path, report_json: str | Path,
                     smiles_column: str = "smiles") -> dict:
    """Copy source fields and append parsed/descriptor/QC fields.

    Original records are preserved verbatim. No salt stripping, neutralization,
    mixture splitting, canonical replacement, or stereochemistry removal occurs.
    Duplicate groups use isomeric canonical SMILES and are annotations only.
    """
    import json
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors, rdMolDescriptors

    source = Path(input_csv)
    target = Path(output_csv)
    report_path = Path(report_json)
    target.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or smiles_column not in reader.fieldnames:
            raise ValueError(f"Input must contain '{smiles_column}'")
        fields = list(reader.fieldnames)
        records = list(reader)
    groups: dict[str, list[int]] = defaultdict(list)
    valid = invalid = missing = 0
    annotated = []
    for i, row in enumerate(records):
        raw = row.get(smiles_column, "") or ""
        mol = Chem.MolFromSmiles(raw) if raw.strip() else None
        if not raw.strip():
            status = "missing_smiles"; missing += 1
        elif mol is None:
            status = "invalid_smiles"; invalid += 1
        else:
            status = "valid"; valid += 1
            canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            groups[canonical].append(i)
        item = dict(row)
        item.update({"structure_status": status, "canonical_isomeric_smiles": "", "inchikey_rdkit": "",
                     "formula_rdkit": "", "molecular_weight_rdkit": "", "duplicate_structure_group": "",
                     "validation_error": ""})
        if mol is not None:
            item["canonical_isomeric_smiles"] = canonical
            item["inchikey_rdkit"] = Chem.MolToInchiKey(mol)
            item["formula_rdkit"] = rdMolDescriptors.CalcMolFormula(mol)
            item["molecular_weight_rdkit"] = f"{Descriptors.MolWt(mol):.6f}"
        elif raw.strip():
            item["validation_error"] = "RDKit could not parse supplied SMILES"
        annotated.append(item)
    duplicate_groups = 0
    for canonical, ixes in groups.items():
        if len(ixes) > 1:
            duplicate_groups += 1
            group_id = hashlib.sha256(canonical.encode()).hexdigest()[:16]
            for i in ixes:
                annotated[i]["duplicate_structure_group"] = group_id
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + [k for k in annotated[0] if k not in fields] if annotated else fields)
        writer.writeheader(); writer.writerows(annotated)
    versions = {name: _version(name) for name in ("rdkit", "pandas", "torch", "torch-geometric")}
    report = {"input": str(source), "output": str(target), "rows": len(records), "valid_smiles": valid,
              "invalid_smiles": invalid, "missing_smiles": missing, "duplicate_structure_groups": duplicate_groups,
              "independent_identifier_validation": "not performed by this local-only function; use the optional external crosswalk workflow",
              "salt_mixture_policy": "preserved as supplied; salts remain disconnected components; mixtures are not split",
              "stereochemistry_policy": "preserved; canonical duplicate key uses isomeric SMILES",
              "software_versions": {**versions, "rdkit_runtime": rdBase.rdkitVersion}}
    report_path.write_text(__import__("json").dumps(report, indent=2), encoding="utf-8")
    return report


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
