#!/usr/bin/env bash
# CLAIM item 30: sensitivity to initialisation.
# Retrains the primary model with further training seeds on the SAME partition
# and reports the spread of test ROC-AUC. The primary run (config seed) counts
# as the first seed; SEEDS lists the additional ones.
#
#   bash scripts/run_multiseed.sh [config]          SEEDS="43 44 45 46" by default
set -euo pipefail
CONFIG=${1:-configs/fracatlas_efficientnet_b0.yaml}
SEEDS=${SEEDS:-"43 44 45 46"}
read -r OUTDIR ARCH <<<"$(python -c "
from src.config import load_config; import sys
c = load_config(sys.argv[1]); print(c.output_dir, c.model.architecture)" "$CONFIG")"
for SEED in $SEEDS; do
  if [ -e "${OUTDIR}_seed${SEED}/metrics/${ARCH}_training.json" ]; then
    echo "=== seed $SEED already done ==="; continue
  fi
  echo "=== seed $SEED ==="
  python -m src.train --config "$CONFIG" --seed "$SEED" --output-suffix "seed$SEED"
done
python scripts/summarise_multiseed.py --config "$CONFIG"
