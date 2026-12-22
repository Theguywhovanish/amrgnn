#!/usr/bin/env bash
# Run inside the amrgnn-protein-pilot container, from /work.
set -euo pipefail
export PATH="/opt/conda/bin:$PATH"
export CONDA_PREFIX=/opt/conda
mkdir -p data/protein_databases/amrfinder data/protein_databases/abricate
mkdir -p experiments/gene_string_linux_pilot/logs

micromamba env export -n base --explicit > experiments/gene_string_linux_pilot/environment-explicit.txt
amrfinder --version > experiments/gene_string_linux_pilot/logs/amrfinder-version.txt 2>&1
abricate --version > experiments/gene_string_linux_pilot/logs/abricate-version.txt 2>&1
prokka --version > experiments/gene_string_linux_pilot/logs/prokka-version.txt 2>&1
diamond version > experiments/gene_string_linux_pilot/logs/diamond-version.txt 2>&1

# Download a compatible AMRFinder database. Preserve the resolved version path.
amrfinder_update --database /work/data/protein_databases/amrfinder --threads 2 \
  > experiments/gene_string_linux_pilot/logs/amrfinder-update.log 2>&1
amr_db=$(readlink -f /work/data/protein_databases/amrfinder/latest)
test -s "$amr_db/version.txt"

# Preserve the packaged ABRicate reference sequences and indexes without editing them.
for database in ncbi vfdb; do
  source_db="/opt/conda/db/$database"
  test -s "$source_db/sequences"
  if [ ! -e "/work/data/protein_databases/abricate/$database" ]; then
    cp -a "$source_db" "/work/data/protein_databases/abricate/$database"
  fi
done
abricate --datadir /work/data/protein_databases/abricate --list \
  > experiments/gene_string_linux_pilot/logs/abricate-databases.txt 2>&1
amrfinder --database "$amr_db" --list_organisms \
  > experiments/gene_string_linux_pilot/logs/amrfinder-organisms.txt 2>&1
python - "$amr_db" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path('conf/gene_string/kpn_linux_pilot.json')
config = json.loads(path.read_text())
config['databases']['amrfinder'] = sys.argv[1]
path.write_text(json.dumps(config, indent=2) + '\n')
print('Pinned AMRFinder database:', sys.argv[1])
PY
