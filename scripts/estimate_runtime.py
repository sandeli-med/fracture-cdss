"""
Profile this machine and estimate how long the full experiment will take.

Runs a short, real training benchmark (forward pass, loss, backward pass,
optimiser step) at the configured batch size and image size, then extrapolates
to the full schedule. The numbers come from measurement on your hardware, not
from a table of typical values.

Usage
-----
    python scripts/estimate_runtime.py
    python scripts/estimate_runtime.py --dataset-size 4083 --steps 8
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import build_model, count_parameters

ARCHS = ("efficientnet_b0", "resnet50", "vgg16")


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds/60:.0f} min"
    return f"{seconds/3600:.1f} h"


def describe_machine() -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
        "cores": None,
        "ram_gb": None,
        "gpu": None,
        "vram_gb": None,
        "backend": "cpu",
    }
    import os
    info["cores"] = os.cpu_count()
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except ImportError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_gb=round(p.total_memory / 1024**3, 1),
                    backend="cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info.update(gpu="Apple Silicon (MPS)", backend="mps")
    return info


def benchmark(arch: str, device: torch.device, batch: int, size: int,
              steps: int) -> float:
    """Seconds per training step, measured. Warm-up steps are discarded."""
    model = build_model(arch, pretrained=False).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.BCEWithLogitsLoss()
    x = torch.randn(batch, 3, size, size, device=device)
    y = torch.randint(0, 2, (batch,), device=device).float()

    def one():
        opt.zero_grad(set_to_none=True)
        crit(model(x).squeeze(1), y).backward()
        opt.step()

    # One timed warm-up doubles as a speed probe. On a slow machine a single
    # VGG16 step can take minutes, so the sample size adapts rather than
    # hanging for an hour to measure something already obvious.
    t0 = time.perf_counter()
    one()
    if device.type == "cuda":
        torch.cuda.synchronize()
    probe = time.perf_counter() - t0
    if probe > 20:
        return probe                      # slow machine: one sample is enough
    steps = max(1, min(steps, int(30 / max(probe, 1e-3))))

    one()                                  # second warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate local runtime")
    ap.add_argument("--dataset-size", type=int, default=4083, help="FracAtlas image count")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=50, help="ceiling; early stopping usually cuts this")
    ap.add_argument("--typical-epochs", type=int, default=25, help="realistic epochs after early stopping")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--arch", default=None,
                    help="internal: benchmark one architecture and print seconds/step")
    args = ap.parse_args()

    # Child mode: measure one architecture and exit. The parent runs each in a
    # separate process because an out-of-memory condition on a low-RAM machine
    # is delivered as SIGKILL by the OS and cannot be caught in-process.
    if args.arch:
        info = describe_machine()
        dev = torch.device(info["backend"])
        try:
            print(f"SECONDS_PER_STEP {benchmark(args.arch, dev, args.batch, args.size, args.steps):.6f}")
        except RuntimeError as e:
            print(f"ERROR {'oom' if 'out of memory' in str(e).lower() else str(e)[:60]}")
        return

    info = describe_machine()
    print("=" * 68)
    print("  MACHINE")
    print("=" * 68)
    for k in ("os", "python", "torch", "cpu", "cores", "ram_gb", "gpu", "vram_gb"):
        if info[k] is not None:
            print(f"  {k:10s} {info[k]}")

    device = torch.device(info["backend"])
    batch = args.batch
    if info["backend"] == "cuda" and info["vram_gb"] and info["vram_gb"] < 7.5:
        batch = 16
        print(f"\n  NOTE: under 8 GB VRAM. Benchmarking at batch_size={batch};"
              f" set the same in your configs.")
    if info["backend"] == "cpu":
        print("\n  WARNING: no GPU detected. The estimates below will be large.")

    train_n = int(args.dataset_size * 0.70)
    steps_per_epoch = max(1, train_n // batch)

    print("\n" + "=" * 68)
    print(f"  BENCHMARK  (batch={batch}, {args.size}x{args.size}, "
          f"{steps_per_epoch} steps/epoch on {train_n} training images)")
    print("=" * 68)

    import subprocess
    totals, failed = {}, []
    for arch in ARCHS:
        r = subprocess.run(
            [sys.executable, __file__, "--arch", arch, "--batch", str(batch),
             "--size", str(args.size), "--steps", str(args.steps)],
            capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines()
                     if l.startswith("SECONDS_PER_STEP")), None)
        if line is None:
            reason = ("insufficient memory (process killed by the OS)"
                      if r.returncode < 0 or "oom" in r.stdout.lower()
                      else (r.stderr.strip().splitlines() or ["failed"])[-1][:60])
            print(f"  {arch:18s} FAILED: {reason}")
            print(f"  {'':18s} lower batch_size in configs/fracatlas_{arch}.yaml, "
                  f"or skip this architecture")
            failed.append(arch)
            continue
        sec = float(line.split()[1])
        params = count_parameters(build_model(arch, pretrained=False))["total"]
        epoch_s = sec * steps_per_epoch
        run_s = epoch_s * args.typical_epochs
        totals[arch] = run_s
        print(f"  {arch:18s} {sec*1000:7.0f} ms/step   {human(epoch_s):>8s}/epoch"
              f"   {human(run_s):>8s} total   ({params/1e6:.1f} M params)")

    if not totals:
        print("\n  Every architecture failed. Lower batch_size and rerun.")
        return
    if failed:
        print(f"\n  {len(failed)} architecture(s) could not run here: {', '.join(failed)}.")
        print("  The estimate below covers only those that did. If you cannot train")
        print("  them at all, say so in Section 4.4 rather than omitting them silently.")

    print("\n" + "=" * 68)
    print("  FULL EXPERIMENT ESTIMATE")
    print("=" * 68)
    three = sum(totals.values())
    extras = {
        "classical baselines (GLCM, CPU-bound)": 600,
        "external testing on ~20k images": totals.get("efficientnet_b0", 600) * 0.12,
        "figures and Grad-CAM": 300,
        "test suite + mutation testing": 1000,
    }
    print(f"  three training runs                        {human(three):>10s}")
    for k, v in extras.items():
        print(f"  {k:42s} {human(v):>10s}")
    base = three + sum(extras.values())
    print(f"  {'-'*42} {'-'*10}")
    print(f"  {'MINIMUM PATH (no multi-seed)':42s} {human(base):>10s}")
    multi = totals.get("efficientnet_b0", 0) * 5
    print(f"  {'plus multi-seed, 5 runs (CLAIM item 30)':42s} {human(multi):>10s}")
    print(f"  {'FULL PATH':42s} {human(base + multi):>10s}")

    print("\n" + "=" * 68)
    print("  RECOMMENDATION")
    print("=" * 68)
    total_h = (base + multi) / 3600
    if info["backend"] == "cuda" and total_h < 8:
        print("  Comfortable. Run everything, including the multi-seed.")
    elif info["backend"] == "cuda":
        print("  Workable but long. Run the three architectures and the external")
        print("  test first, then start the multi-seed overnight.")
    elif info["backend"] == "mps":
        print("  Apple Silicon works but is slower than CUDA and some ops fall back")
        print("  to CPU. Expect the upper end of these estimates.")
    else:
        print("  CPU only. The minimum path alone is "
              f"{human(base)}, which is not practical in one sitting.")
        print("  Options, in order of preference:")
        print("    1. Borrow a GPU. A few hours of rented time costs about 2 USD.")
        print("    2. Run EfficientNet-B0 and the classical baselines only, and")
        print("       state in Section 4.4 that the CNN baselines were not trained")
        print("       for reasons of compute. That is honest and reviewable.")
        print("    3. Do NOT shrink the dataset or the image size to make it fit.")
        print("       That changes the experiment, not just its cost.")

    print("\n  These are measured on this machine, not typical values. Early")
    print(f"  stopping often ends before {args.typical_epochs} epochs, so the real")
    print("  time is frequently lower.")


if __name__ == "__main__":
    main()
