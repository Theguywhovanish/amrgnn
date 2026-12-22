"""Resumable sequential orchestration to avoid GPU/WSL memory contention."""
import subprocess
import sys
import time
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    out = ROOT / 'experiments/fully_combined_mutations_all8'
    out.mkdir(parents=True, exist_ok=True)
    stages = [
        ('train_existing_six', ['train_fully_combined_mutations.py', '--existing-six']),
        ('select_two_additional_antibiotics', ['select_two_more_paper_unitigs.py']),
        ('train_all_eight_resume', ['train_fully_combined_mutations.py']),
    ]
    started = time.monotonic()
    try:
        for stage, args in stages:
            save(out / 'pipeline_status.json', dict(status='running', stage=stage, seconds=time.monotonic()-started))
            print('PIPELINE STAGE', stage, flush=True)
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts' / args[0]), *args[1:]], cwd=ROOT, check=True)
        save(out / 'pipeline_status.json', dict(status='complete', seconds=time.monotonic()-started))
    except Exception as error:
        save(out / 'pipeline_status.json', dict(status='failed', stage=stage, error=str(error), seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main()
