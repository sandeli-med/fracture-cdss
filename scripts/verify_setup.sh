#!/usr/bin/env bash
# Stage 0 acceptance check. Run this before touching any data.
set -uo pipefail
fail=0
ok()   { echo "  [ OK ] $1"; }
bad()  { echo "  [FAIL] $1"; fail=1; }

echo "=== 1. Python version (need >= 3.10) ==="
python -c "import sys; v=sys.version_info; \
  sys.exit(0 if (v.major,v.minor)>=(3,10) else 1)" \
  && ok "python $(python -c 'import sys;print(sys.version.split()[0])')" \
  || bad "python too old: $(python -V)"

echo "=== 2. Required packages ==="
python - <<'PY'
import importlib, sys
missing=[]
for m in ["torch","torchvision","numpy","pandas","sklearn","skimage","scipy",
          "matplotlib","PIL","yaml","pytest"]:
    try: importlib.import_module(m)
    except ImportError: missing.append(m)
if missing:
    print("  [FAIL] missing:", ", ".join(missing)); sys.exit(1)
print("  [ OK ] all imports resolve")
PY
[ $? -ne 0 ] && fail=1

echo "=== 3. GPU ==="
python - <<'PY'
import torch
if torch.cuda.is_available():
    print(f"  [ OK ] {torch.cuda.get_device_name(0)}  "
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB  "
          f"CUDA {torch.version.cuda}")
    if torch.cuda.get_device_properties(0).total_memory/1024**3 < 7.5:
        print("  [WARN] under 8 GB: reduce batch_size to 16 in the config")
else:
    print("  [WARN] no GPU. Training will run on CPU and take many hours per config.")
PY

echo "=== 4. GPU actually computes (not just visible) ==="
python - <<'PY'
import torch, sys
if not torch.cuda.is_available():
    print("  [SKIP] no GPU"); sys.exit(0)
try:
    a=torch.randn(512,512,device="cuda"); b=(a@a).sum().item()
    torch.cuda.synchronize()
    print("  [ OK ] matmul on device succeeded")
except Exception as e:
    print("  [FAIL] GPU visible but unusable:", e); sys.exit(1)
PY
[ $? -ne 0 ] && fail=1

echo "=== 5. Test suite ==="
python -m pytest tests/ -q --no-header 2>&1 | tail -3

echo
if [ $fail -eq 0 ]; then
  echo "Stage 0 checks passed. Proceed to Stage 1 (data)."
else
  echo "Stage 0 FAILED. Fix the items above before downloading data."
  exit 1
fi
