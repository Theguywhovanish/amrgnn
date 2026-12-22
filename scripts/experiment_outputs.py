"""Keep incompatible result tables and partial runs apart."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def task_indices(total, folds, smoke):
    if folds:
        if len(set(folds)) != len(folds) or min(folds) < 1 or max(folds) > total:
            raise ValueError(f"Expected distinct task numbers in 1..{total}")
        return [i - 1 for i in folds]
    return list(range(1 if smoke else total))


def run_output(args, default):
    mode = args.mode
    selected = {"folds": sorted(args.folds or []),
                "drugs": sorted(getattr(args, "drugs", None) or [])}
    if mode != "two_stage" and selected["drugs"]:
        raise ValueError("--drugs is only supported with --mode two_stage")
    if args.output is None:
        out = default.with_name(default.name + "_smoke") if args.smoke else default
        # The historical joint-only tools read the HeteroSAGE and Model C roots.
        if mode != "joint" or default.name in {"amr_drug_cross_attn", "amr_drug_film"}:
            out = out / mode
        if getattr(args, "drug_encoder", "gine") != "gine":
            out = out / args.drug_encoder
        if any(selected.values()):
            tag = hashlib.sha256(json.dumps(selected).encode()).hexdigest()[:10]
            out = out / f"subset_{tag}"
    else:
        out = Path(args.output)
    manifest = out / "manifest.json"
    if manifest.is_file():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("mode") != mode or (old.get("status") == "smoke_complete") != args.smoke:
            raise ValueError(f"Incompatible previous run in {out}. Choose a separate --output.")
        if old.get("status") == "complete" and any(selected.values()) and mode != "two_stage":
            raise ValueError(f"A subset would overwrite the full run in {out}")
    if (out / ("folds.csv" if mode == "two_stage" else "fold_metrics.csv")).exists():
        raise ValueError(f"Conflicting result tables in {out}. Choose a separate --output.")
    return out


def run_status(smoke, completed, expected):
    if smoke:
        return "smoke_complete"
    return "complete" if completed == expected else "partial"
