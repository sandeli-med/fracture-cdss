#!/usr/bin/env bash
# Download both datasets (CC BY 4.0, no login), verify their MD5 against
# figshare and lay them out under data/. See scripts/download_data.py.
#
#   bash scripts/download_data.sh              # both (about 15.5 GB)
#   bash scripts/download_data.sh fracatlas    # primary dataset only (0.3 GB)
set -euo pipefail
python scripts/download_data.py --dataset "${1:-both}" --out data
echo "Verify with: python -c \"from src.dataset import load_fracatlas_manifest as f; print(f('data/FracAtlas').label.value_counts())\""
