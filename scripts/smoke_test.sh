#!/usr/bin/env bash
# End-to-end smoke test of run_all.sh on SYNTHETIC data (CPU, a few minutes).
# Checks that every stage runs, the multi-seed stage included, and that every
# file the paper filler needs exists. The synthetic FracAtlas stand-in carries
# the defects of the real release (truncated JPEGs, images in both class
# folders), so the loader's exclusions are exercised too.
set -euo pipefail
rm -rf results/_smoke data/_synthetic
python scripts/make_synthetic_data.py --out data/_synthetic
CFG=configs/smoke_efficientnet_b0.yaml CFG_R50=configs/smoke_resnet50.yaml \
CFG_VGG=configs/smoke_vgg16.yaml OUT=results/_smoke/efficientnet_b0 \
OUT_R50=results/_smoke/resnet50 OUT_VGG=results/_smoke/vgg16 \
EXT_ROOT=data/_synthetic/GRAZPEDWRI-DX SEEDS="43" \
bash scripts/run_all.sh --skip-mutation
for f in efficientnet_b0_training.json efficientnet_b0_eval.json all_models.json \
         external_grazpedwri_eval.json inference_timing.json multiseed_summary.json \
         gradcam_cases.json; do
  test -s "results/_smoke/efficientnet_b0/metrics/$f" || { echo "MISSING $f"; exit 1; }
done
python - <<'PY'
import json
t = json.load(open("results/_smoke/efficientnet_b0/metrics/efficientnet_b0_training.json"))
a = t["data_audit"]
assert len(a["excluded_unreadable"]) == 3, a["excluded_unreadable"]
assert len(a["in_both_class_folders"]) == 2 and a["n_excluded"] == 3, a
assert a["files_found"] == 242 and a["unique_image_ids"] == 240 and a["n_included"] == 237, a
e = json.load(open("results/_smoke/efficientnet_b0/metrics/efficientnet_b0_eval.json"))
assert "high_sensitivity_operating_point" in e
x = json.load(open("results/_smoke/efficientnet_b0/metrics/external_grazpedwri_eval.json"))
assert x["bootstrap_ci"]["resampling_unit"].startswith("cluster")
tm = json.load(open("results/_smoke/efficientnet_b0/metrics/inference_timing.json"))
assert all(v["device"] == "cpu" for v in tm.values())
print("data audit, operating points, clustered CIs and CPU timing: as expected")
PY
echo "SMOKE TEST PASSED (synthetic data: these numbers mean nothing clinically)"
