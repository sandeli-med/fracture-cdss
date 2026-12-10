#!/usr/bin/env bash
# Run the complete experimental pipeline end to end.
#
# Safe to re-run: every stage checks for its own output and skips if present,
# so an interrupted run resumes rather than restarting. Stops on the first
# failure instead of continuing with a broken intermediate result.
#
#   bash scripts/run_all.sh                    # everything
#   bash scripts/run_all.sh --skip-multiseed   # omit the 5-seed run
#   bash scripts/run_all.sh --skip-vgg         # omit VGG16 (slowest baseline)
#   bash scripts/run_all.sh --skip-external    # omit GRAZPEDWRI-DX (paper cannot be completed)
#   bash scripts/run_all.sh --quick-check      # verify only, train nothing
#   bash scripts/run_all.sh --skip-mutation    # omit the ~45 min mutation campaign

set -uo pipefail

RUN_MULTISEED=1; RUN_VGG=1; QUICK=0; RUN_MUT=1; RUN_EXT=1
for a in "$@"; do
  case "$a" in
    --skip-multiseed) RUN_MULTISEED=0 ;;
    --skip-vgg)       RUN_VGG=0 ;;
    --quick-check)    QUICK=1 ;;
    --skip-mutation)  RUN_MUT=0 ;;
    --skip-external)  RUN_EXT=0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

# Paths can be overridden from the environment (used by scripts/smoke_test.sh).
CFG=${CFG:-configs/fracatlas_efficientnet_b0.yaml}
CFG_R50=${CFG_R50:-configs/fracatlas_resnet50.yaml}
CFG_VGG=${CFG_VGG:-configs/fracatlas_vgg16.yaml}
OUT=${OUT:-results/fracatlas_efficientnet_b0}
OUT_R50=${OUT_R50:-results/fracatlas_resnet50}
OUT_VGG=${OUT_VGG:-results/fracatlas_vgg16}
EXT_ROOT=${EXT_ROOT:-data/GRAZPEDWRI-DX}
MUT_SENTINEL=${MUT_SENTINEL:-results/metrics/mutation_testing.json}
LOGS=$OUT/logs
mkdir -p "$LOGS"
MASTER=$LOGS/run_all_$(date +%Y%m%d_%H%M%S).log
START=$(date +%s)

say()  { echo -e "\n\033[1m=== $* ===\033[0m" | tee -a "$MASTER"; }
info() { echo "    $*" | tee -a "$MASTER"; }
die()  { echo -e "\033[31m    FAILED: $*\033[0m" | tee -a "$MASTER"; \
         echo "    see $MASTER"; exit 1; }
elapsed() { local s=$(( $(date +%s) - START )); printf '%dh%02dm' $((s/3600)) $((s%3600/60)); }

stage() {                      # stage <name> <sentinel-file> <command...>
  local name=$1 sentinel=$2; shift 2
  if [ -e "$sentinel" ]; then
    info "[skip] $name already done ($sentinel)"; return 0
  fi
  say "$name"
  local t0=$(date +%s)
  if "$@" >>"$MASTER" 2>&1; then
    info "[ ok ] $name in $(( ($(date +%s)-t0)/60 )) min   (total $(elapsed))"
  else
    die "$name"
  fi
}

say "ENVIRONMENT"
python -c "
from src.utils import capture_environment; import json
e=capture_environment(); print(json.dumps(e, indent=2))
print('GPU:', e['gpu'] or 'NONE - this will be very slow')" | tee -a "$MASTER"

say "VERIFICATION (nothing downstream is trustworthy if this fails)"
python -m pytest tests/ -q --no-header 2>&1 | tail -3 | tee -a "$MASTER"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "test suite"

if [ "$QUICK" -eq 1 ]; then
  python scripts/mutation_test.py 2>&1 | tail -8 | tee -a "$MASTER"
  say "QUICK CHECK COMPLETE - nothing was trained"; exit 0
fi

if [ "$RUN_MUT" -eq 1 ]; then
stage "Mutation testing (58 injected defects)" \
      "$MUT_SENTINEL" \
      python scripts/mutation_test.py
else
  info "[skip] mutation testing by request (--skip-mutation)"
fi

stage "Train EfficientNet-B0" \
      "$OUT/metrics/efficientnet_b0_training.json" \
      python -m src.train --config "$CFG" --resume

stage "Train ResNet-50" \
      "$OUT_R50/metrics/resnet50_training.json" \
      python -m src.train --config "$CFG_R50" --resume

if [ "$RUN_VGG" -eq 1 ]; then
  stage "Train VGG16" \
        "$OUT_VGG/metrics/vgg16_training.json" \
        python -m src.train --config "$CFG_VGG" --resume
else
  info "[skip] VGG16 by request. State this in Section 4.4; do not omit it silently."
fi

CNN_DIRS="$OUT $OUT_R50"; [ "$RUN_VGG" -eq 1 ] && CNN_DIRS="$CNN_DIRS $OUT_VGG"
stage "Collect predictions + train classical baselines (same split)" \
      "$OUT/predictions/all.csv" \
      python -m src.collect_predictions --config "$CFG" --cnn-dirs $CNN_DIRS
stage "Metrics, bootstrap CIs, DeLong and McNemar" \
      "$OUT/metrics/all_models.json" \
      python -m src.evaluate --config "$CFG" \
             --predictions "$OUT/predictions/all.csv"

if [ "$RUN_EXT" -eq 1 ]; then
stage "External testing on GRAZPEDWRI-DX (threshold frozen)" \
      "$OUT/metrics/external_grazpedwri_eval.json" \
      python -m src.external_test \
             --config "$CFG" \
             --checkpoint "$OUT/efficientnet_b0_best.pt" \
             --external-root "$EXT_ROOT" \
             --internal-eval "$OUT/metrics/efficientnet_b0_eval.json"
else
  info "[skip] external testing by request. Section IV-D cannot be filled without it."
fi

# Figures and latency come BEFORE the optional multi-seed stage: they are
# needed by the paper, the multi-seed study is not, and a failure there used
# to end the run with no figure and no latency file written.
say "FIGURES"
python scripts/generate_figures.py --config "$CFG" \
  2>&1 | tee -a "$MASTER"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "figures"

if [ "$RUN_MULTISEED" -eq 1 ]; then
  stage "Multi-seed study on the same partition (CLAIM item 30)" \
        "$OUT/metrics/multiseed_summary.json" \
        bash scripts/run_multiseed.sh "$CFG"
else
  info "[skip] multi-seed by request. The paper then states that a single seed was used."
fi

say "SUMMARY  (total $(elapsed))"
python - <<'PY' | tee -a "$MASTER"
import json, pathlib
import os
M = pathlib.Path(os.environ.get('OUT','results/fracatlas_efficientnet_b0'))/'metrics'
def g(n):
    p = M/n
    return json.loads(p.read_text()) if p.exists() else None
ev, ex = g('efficientnet_b0_eval.json'), g('external_grazpedwri_eval.json')
if ev:
    t, c = ev['test_metrics'], ev['bootstrap_ci']
    print('  INTERNAL TEST')
    for k in ('accuracy','recall_sensitivity','specificity','roc_auc','pr_auc'):
        v = t.get(k)
        if v is None: continue
        ci = c.get(k)
        print(f"    {k:20s} {v:.3f}" + (f"  [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]" if ci else ""))
    print('    confusion', t['confusion_matrix'])
    hs = ev.get('high_sensitivity_operating_point')
    if hs:
        h = hs['test_metrics']
        print(f"    triage threshold {hs['threshold']:.3f} (validation sensitivity "
              f"{hs['val_sensitivity']:.3f}): test sensitivity "
              f"{h['recall_sensitivity']:.3f}, specificity {h['specificity']:.3f}")
tr = g('efficientnet_b0_training.json')
if tr and tr.get('data_audit'):
    a = tr['data_audit']
    print(f"  DATA AUDIT  kept {a['n_included']} of {a['unique_image_ids']} images; "
          f"excluded {len(a['excluded_unreadable'])} unreadable, "
          f"{len(a['excluded_folder_csv_conflict'])} folder/CSV conflicts, "
          f"{len(a['excluded_ambiguous_label'])} ambiguous; "
          f"{len(a['in_both_class_folders'])} in both class folders")
if ex:
    print('  EXTERNAL TEST')
    print(f"    roc_auc              {ex['test_metrics']['roc_auc']:.3f}")
    print(f"    delta vs internal    {ex['delta_roc_auc_external_minus_internal']:+.3f}")
print('\n  Next: python scripts/fill_placeholders.py --docx paper/template.tex \\')
print('              --results', M.parent, '--out paper/paper_filled.tex')
PY
info "full log: $MASTER"
