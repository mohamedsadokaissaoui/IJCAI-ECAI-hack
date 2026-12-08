#!/usr/bin/env bash
# Full pipeline: templates -> 4 views x K folds -> fusion -> inference.
set -euo pipefail
CONFIG=${CONFIG:-configs/default.yaml}
FOLDS=${FOLDS:-5}
VIEWS=${VIEWS:-"global forensic region diff"}

python scripts/build_templates.py --config "$CONFIG"
for view in $VIEWS; do
  for fold in $(seq 0 $((FOLDS - 1))); do
    PYTHONPATH=src python -m freuid.train --config "$CONFIG" --view "$view" --fold "$fold"
  done
done
PYTHONPATH=src python -m freuid.stack --runs runs
PYTHONPATH=src python -m freuid.infer --config "$CONFIG" --runs runs --out submission.csv
