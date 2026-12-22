#!/usr/bin/env bash
# Docker working directory: /work. This pilot does not use phenotype labels to train.
set -euo pipefail
export PATH="/opt/conda/bin:$PATH"
export CONDA_PREFIX=/opt/conda
export PYTHONPATH=src
config=conf/gene_string/kpn_linux_pilot.json
for stage in doctor audit annotate map graph report; do
  python -u -m gene_string --config "$config" --stage "$stage" --limit 12
done
