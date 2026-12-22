"""Read progress artifacts only; does not start or change the analysis job."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'experiments/gene_string_full'
status=json.loads((root/'full_run_status.json').read_text())
completed={p.parents[1].name for p in (root/'isolates').glob('*/*/complete.json')}
mapped={p.parent.name for p in (root/'context/isolates').glob('*/complete.json')}
print(json.dumps(dict(stage=status['stage'],state=status['status'],
    annotation_completed=len(completed),protein_mapping_completed=len(mapped),
    total=1667,phenotype_training='not run',last_stage_detail=status),indent=2))
