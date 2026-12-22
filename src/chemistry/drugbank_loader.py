"""Read authorized DrugBank XML/structure-link exports without downloading them.

The caller supplies a local file obtained under their DrugBank license. This
module never authenticates, downloads, or writes licensed source records.
"""
from __future__ import annotations

import csv
import datetime as dt
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(node: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in node.iter() if _local(child.tag) == name]


def _text(node: ET.Element, name: str) -> str | None:
    found = next((c for c in node.iter() if _local(c.tag) == name), None)
    return found.text.strip() if found is not None and found.text else None


def iter_drugbank_xml(path: str | Path, retrieval_date: str | None = None) -> Iterator[dict]:
    """Yield general chemical metadata from a local DrugBank XML export.

    XML records remain intact on disk; yielded rows are a derived catalog view.
    Salt/mixture behavior is intentionally not normalized here.
    """
    path = Path(path)
    date = retrieval_date or dt.date.today().isoformat()
    root = ET.parse(path).getroot()
    version = root.attrib.get("version")
    for drug in (x for x in root.iter() if _local(x.tag) == "drug"):
        drugbank_id = next((x.text.strip() for x in drug if _local(x.tag) == "drugbank-id" and x.attrib.get("primary") == "true" and x.text), None)
        if not drugbank_id:
            drugbank_id = next((x.text.strip() for x in drug if _local(x.tag) == "drugbank-id" and x.text), None)
        if not drugbank_id:
            continue
        external = {}
        for item in _children(drug, "external-identifier"):
            resource, identifier = _text(item, "resource"), _text(item, "identifier")
            if resource and identifier:
                external.setdefault(resource.lower(), []).append(identifier)
        rows = {
            "drugbank_id": drugbank_id,
            "name": _text(drug, "name"),
            "synonyms": "|".join(x.text.strip() for x in _children(drug, "synonym") if x.text),
            "molecular_formula": None,
            "smiles": None,
            "inchi": None,
            "inchikey": None,
            "molecular_weight": None,
            "pubchem_cid": "|".join(external.get("pubchem compound", [])) or None,
            "chembl_id": "|".join(external.get("chembl", [])) or None,
            "chebi_id": "|".join(external.get("chebi", [])) or None,
            "database_version": version,
            "source_reference": str(path),
            "retrieval_date": date,
        }
        references = [x.text.strip() for x in _children(drug, "pubmed-id") if x.text]
        if references:
            rows["source_references"] = "|".join(references)
        else:
            rows["source_references"] = None
        # DrugBank XML structure tags commonly use <calculated-properties>.
        for prop in _children(drug, "property"):
            kind, value = _text(prop, "kind"), _text(prop, "value")
            if not kind or not value:
                continue
            key = kind.lower()
            if key in {"molecular formula", "molecular weight", "smiles", "inchi", "inchikey"}:
                col = {"molecular formula": "molecular_formula", "molecular weight": "molecular_weight", "smiles": "smiles", "inchi": "inchi", "inchikey": "inchikey"}[key]
                rows[col] = value
        for struct in _children(drug, "structure"):
            for tag, col in (("smiles", "smiles"), ("inchi", "inchi"), ("inchikey", "inchikey")):
                value = _text(struct, tag)
                if value and not rows[col]:
                    rows[col] = value
        yield rows


def read_structure_link_csv(path: str | Path, retrieval_date: str | None = None) -> list[dict]:
    """Read a licensed DrugBank structure external-links CSV unchanged in values."""
    path = Path(path)
    date = retrieval_date or dt.date.today().isoformat()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("DrugBank CSV has no header")
        return [dict(record, source_reference=str(path), retrieval_date=date) for record in reader]
