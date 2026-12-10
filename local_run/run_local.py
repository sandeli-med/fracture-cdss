r"""Run the fracture study on this computer. No graphics card is needed, only time.

    python run_local.py check     tests, a rehearsal on synthetic images, download of the
                                  ImageNet weights, unpacking and checking of the two data
                                  sets, speed of this computer (30 to 60 minutes)
    python run_local.py run       the study itself (several days on a laptop; the check prints an estimate)
    python run_local.py pack      pack again what exists in the results folder

Both commands can be stopped and started again: finished work is kept.
The start files 1_CHECK.bat and 2_RUN.bat call this script.

Folders, all next to this file:
    fracture-cdss\   the study code
    data\            put the two data sets here (zip files or unpacked folders)
    results\         what the study writes
    check\           what the check writes
"""
from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "fracture-cdss" if (HERE / "fracture-cdss").is_dir() else HERE.parent    # package or repository
BASE = Path(os.environ.get("FRACTURE_CDSS_LOCAL_BASE") or HERE)
DATA = BASE / "data"
WORK = BASE / "results"
CHECK = BASE / "check"
WEIGHTS = BASE / "weights"
CACHE = BASE / "external_cache"
PY = sys.executable
SEEDS = ["43", "44", "45", "46"]
ARCHS = ("efficientnet_b0", "resnet50", "vgg16")
SELFTEST_EPOCHS = os.environ.get("FRACTURE_CDSS_SELFTEST_EPOCHS")     # developer self-test only
MIN_F, MIN_NF, MIN_EXT = (1, 1, 1) if SELFTEST_EPOCHS else (700, 3000, 20000)
TEST_SUITE_MINUTES = 60
PART_BYTES = 18_000_000                                              # each zip stays small enough to attach
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
       "PYTHONDONTWRITEBYTECODE": "1"}
LOG: Path | None = None

# Calibration of the duration estimate, from the run of 18 Nov 2026 on a 2-core
# Xeon (measured there: 2.40 and 5.07 s per training step of 32 images; a
# head-only epoch took 53 and 58 step-times, a fine-tuning epoch 133 and 125;
# the runs stopped after 26 and 24 epochs).
HEAD_EPOCH_STEPS, FULL_EPOCH_STEPS = 55, 129
TYPICAL_FULL_EPOCHS, HEAD_EPOCHS = 15, 10
EXTERNAL_TEST_STEPS, GRADCAM_STEPS = 322, 635                        # forward passes over 20,327 images
FIXED_HOURS = 2.0                                                    # baselines, statistics, figures, cache


def say(text: str = "") -> None:
    print(text, flush=True)
    if LOG is not None:
        try:
            with open(LOG, "a", encoding="utf-8", errors="replace") as fh:
                fh.write(text + "\n")
        except OSError:
            pass


class Stop(Exception):
    """A condition the user can fix; the message says how."""


def stop(message: str) -> None:
    raise Stop(message)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def keep_awake() -> None:
    """Windows only. Ask the system not to go to sleep while this program runs
    (idle timer only; closing the lid still suspends the computer), and switch
    off the console's "QuickEdit" selection, which holds back the output of a
    program after a mouse click in its window until a key is pressed."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)       # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        handle = k32.GetStdHandle(-10)                              # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080)   # QuickEdit off, extended flags on
    except Exception:                                               # never a reason to stop
        pass


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ------------------------------------------------------------------- data
def unpack_zips() -> None:
    """Unpack every zip in data\\ once, into data\\<name>_unpacked\\."""
    DATA.mkdir(parents=True, exist_ok=True)
    for z in sorted(DATA.glob("*.zip")):
        target = DATA / (z.stem.replace(" ", "_") + "_unpacked")
        done = target / "UNPACKED_OK.txt"
        if done.exists():
            continue
        try:
            zf = zipfile.ZipFile(z)
            infos = zf.infolist()
        except (zipfile.BadZipFile, OSError):
            stop(f"{z.name} is not a complete zip file. Download it again.")
        need = sum(i.file_size for i in infos) / 1e9
        if free_gb(DATA) < need + 4:
            stop(f"Not enough free disk space to unpack {z.name}: it needs {need:.1f} GB plus 4 GB of working "
                 f"space, and {free_gb(DATA):.1f} GB are free. Free some space and start again.")
        say(f"unpacking {z.name}: {len(infos):,} files, {need:.1f} GB (once only, please wait)")
        root = target.resolve()
        t0 = time.time()
        with zf:
            for k, info in enumerate(infos, 1):
                dest = (target / info.filename).resolve()
                if root != dest and root not in dest.parents:   # a zip must not write outside its folder
                    stop(f"{z.name} contains an unsafe path: {info.filename}")
                try:
                    zf.extract(info, target)
                except (zipfile.BadZipFile, OSError, EOFError) as e:
                    stop(f"{z.name} is damaged or the disk is full ({type(e).__name__} at {info.filename}). "
                         "Check the free disk space; if there is enough, download the file again.")
                if k % 5000 == 0:
                    say(f"   {k:,} of {len(infos):,} files ({(time.time() - t0) / 60:.0f} min)")
        done.write_text(f"unpacked from {z.name} on {time.strftime('%Y-%m-%d %H:%M')}\n", encoding="utf-8")
        say(f"   done. You may delete {z.name} now to free {z.stat().st_size / 1e9:.1f} GB.")


def find_fracatlas() -> Path | None:
    for nf in sorted(DATA.rglob("Non_fractured")):
        img = nf.parent
        if nf.is_dir() and img.name == "images" and (img / "Fractured").is_dir() and (img.parent / "dataset.csv").exists():
            n_f = sum(1 for _ in (img / "Fractured").iterdir())
            n_nf = sum(1 for _ in nf.iterdir())
            say(f"   FracAtlas found in {img.parent}: {n_f:,} + {n_nf:,} image files")
            if n_f >= MIN_F and n_nf >= MIN_NF:
                return img.parent
    return None


def table_header(path: Path) -> dict:
    """Columns of a metadata table and how the file is written, read with the
    study's own reader (byte-order mark, separator and blanks are handled)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.dataset import grazpedwri_columns, read_metadata_table, sniff_table
    how = sniff_table(path)
    try:
        columns = list(read_metadata_table(path).columns)
    except Exception as e:
        return {**how, "columns": [], "id_column": None, "fracture_column": None, "error": repr(e)[:200]}
    idcol, fcol = grazpedwri_columns(columns)
    return {**how, "columns": columns, "id_column": idcol, "fracture_column": fcol}


def find_grazpedwri() -> Path | None:
    """The folder that holds dataset.csv and the PNG radiographs. It is
    recognised by its content (a dataset.csv with the pictures below it), then
    its columns are checked; what was seen is always said."""
    seen: list[str] = []
    for c in sorted(DATA.rglob("dataset.csv")):
        n = sum(1 for _ in c.parent.rglob("*.png"))
        if n == 0:
            continue                                         # FracAtlas: its pictures are JPEG files
        head = table_header(c)
        ok = bool(head["id_column"] and head["fracture_column"])
        say(f"   dataset.csv with {n:,} PNG files in {c.parent}")
        say(f"      written as {head['encoding']}, separator {head['delimiter']!r}; "
            f"file-name column: {head['id_column']}, fracture column: {head['fracture_column']}")
        if not ok:
            say(f"      columns: {head['columns']}")
            say(f"      first bytes: {head['first_bytes']}")
            seen.append(f"{c}: columns not recognised")
            continue
        if n < MIN_EXT:
            seen.append(f"{c.parent}: only {n:,} PNG files, {MIN_EXT:,} or more are needed (incomplete copy?)")
            continue
        return c.parent
    for line in seen:
        say("   " + line)
    return None


def describe_data_folder(out: Path, max_depth: int = 4) -> None:
    """Write what the data folder contains (folders, files by extension, first
    line of every small table): enough to see a layout without having it."""
    lines = [f"data folder: {DATA}", ""]
    try:
        folders = [DATA, *sorted(p for p in DATA.rglob("*") if p.is_dir())]
        for d in folders:
            depth = len(d.relative_to(DATA).parts)
            if depth > max_depth:
                continue
            files = sorted(f for f in d.iterdir() if f.is_file())
            by_ext: dict[str, int] = {}
            for f in files:
                by_ext[f.suffix.lower() or "(none)"] = by_ext.get(f.suffix.lower() or "(none)", 0) + 1
            lines.append(f"{d.relative_to(DATA).as_posix() or '.'}  |  {len(files)} files {by_ext}  |  "
                         f"e.g. {[f.name for f in files[:3]]}")
            for f in files:
                if f.suffix.lower() in (".csv", ".yaml", ".yml") and f.stat().st_size < 50_000_000:
                    with open(f, "rb") as fh:
                        lines.append(f"      {f.name}: first bytes {fh.read(300)!r}")
            if len(lines) > 400:
                lines.append("... list cut")
                break
    except OSError as e:
        lines.append(f"could not be listed: {e!r}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def locate_data() -> tuple[Path, Path]:
    unpack_zips()
    frac, ext = find_fracatlas(), find_grazpedwri()
    if frac is None:
        stop(f"FracAtlas was not found in {DATA}. Put the FracAtlas zip file (or its unpacked folder) there. "
             "It must contain images\\Fractured, images\\Non_fractured and dataset.csv.")
    if ext is None:
        stop(f"GRAZPEDWRI-DX was not recognised in {DATA}. It must contain dataset.csv and 20,327 PNG files. "
             "The lines above say what was seen. If the Kaggle download is there, send the check file.")
    return frac, ext


# ------------------------------------------------------------------- running
def stream(cmd: list[str], watch: Path | None = None) -> int:
    """Run a command and show its lines. With ``watch`` (a results folder), new
    training lines written to the log files below it are shown as well; lines
    that were there before this start are not repeated."""
    proc = subprocess.Popen(cmd, cwd=REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    last_line = [time.time()]

    def pump() -> None:
        for line in proc.stdout:
            say(line.rstrip("\n"))
            last_line[0] = time.time()
    t = threading.Thread(target=pump, daemon=True)
    t.start()
    seen: dict[Path, int] = {}
    for f in (sorted(watch.glob("*/logs/*.log")) if watch is not None else []):
        try:
            seen[f] = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            pass
    try:
        while proc.poll() is None:
            time.sleep(20 if not SELFTEST_EPOCHS else 2)
            for f in (sorted(watch.glob("*/logs/*.log")) if watch is not None else []):
                try:
                    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for line in lines[seen.get(f, 0):]:
                    parts = line.split("|", 3)
                    if len(parts) == 4 and any(key in line for key in (" epoch ", "early stopping", "Stage",
                                                                       "EXTERNAL", "resumed", "could not be read")):
                        say(f"      {time.strftime('%d %b %H:%M')} {f.parent.parent.name} | {parts[3].strip()[:140]}")
                        last_line[0] = time.time()
                seen[f] = len(lines)
            if time.time() - last_line[0] > 900:
                say(f"      {time.strftime('%d %b %H:%M')} still working (a long step shows no line for a while)")
                last_line[0] = time.time()
    except KeyboardInterrupt:
        # Ctrl+C reaches the child processes too; give them a moment to end,
        # then make sure nothing keeps running behind the closed program.
        try:
            proc.wait(timeout=30)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
        raise
    t.join(timeout=10)
    return proc.returncode


def environment() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "free_disk_gb": round(free_gb(BASE), 1), "base": str(BASE)}
    try:
        import psutil
        import torch
        import torchvision
        sys.path.insert(0, str(REPO))
        from src.utils import describe_cpu
        info.update(torch=torch.__version__, torchvision=torchvision.__version__,
                    cuda=bool(torch.cuda.is_available()), torch_threads=torch.get_num_threads(),
                    ram_gb=round(psutil.virtual_memory().total / 1e9, 1), cpu=describe_cpu())
    except Exception as e:
        info["import_error"] = repr(e)
    return info


def measure_speed() -> dict:
    """Seconds per training step (32 images, forward and backward) for each
    network, measured here, and the duration of the study that follows from it
    with the epoch counts of the earlier CPU run, in the order of the run:
    first the primary analysis (seed 42, three networks), then the further
    training seeds, one network after the other."""
    out: dict = {"seconds_per_training_step": {}, "calibration": {
        "head_epoch_steps": HEAD_EPOCH_STEPS, "full_epoch_steps": FULL_EPOCH_STEPS,
        "head_epochs": HEAD_EPOCHS, "typical_full_epochs": TYPICAL_FULL_EPOCHS,
        "external_test_steps": EXTERNAL_TEST_STEPS, "gradcam_steps": GRADCAM_STEPS, "fixed_hours": FIXED_HOURS}}
    per_seed: dict[str, float] = {}
    primary = FIXED_HOURS
    for arch in ARCHS:
        r = subprocess.run([PY, "scripts/estimate_runtime.py", "--arch", arch, "--steps", "4"], cwd=REPO, env=ENV,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = next((x for x in r.stdout.splitlines() if x.startswith("SECONDS_PER_STEP")), None)
        if line is None:
            out["seconds_per_training_step"][arch] = None
            say(f"   {arch:16s} could not be measured: {(r.stdout + r.stderr).strip()[-200:]}")
            continue
        s = float(line.split()[1])
        out["seconds_per_training_step"][arch] = s
        train = s * (HEAD_EPOCHS * HEAD_EPOCH_STEPS + TYPICAL_FULL_EPOCHS * FULL_EPOCH_STEPS) / 3600
        per_seed[arch] = train + s * EXTERNAL_TEST_STEPS / 3600
        primary += per_seed[arch] + s * GRADCAM_STEPS / 3600
        say(f"   {arch:16s} {s:6.2f} s per training step: one training about {train:4.1f} h")
    if len(per_seed) == len(ARCHS):
        marks = [("primary analysis complete: three networks with training seed 42, external test, Grad-CAM",
                  primary)]
        total = primary
        for arch in ARCHS:
            total += len(SEEDS) * per_seed[arch]
            marks.append((f"{len(SEEDS)} further training seeds of {arch} complete", total))
        out["milestones_hours"] = [[label, round(h, 1)] for label, h in marks]
        out["estimated_hours_total"] = round(total, 1)
        say("   ESTIMATE at the speed just measured, counted from the start of 2_RUN.bat:")
        for label, h in marks:
            say(f"      after about {h:4.0f} h ({h / 24:.1f} days): {label}")
        say("   A laptop slows down when it gets hot, so allow up to 1.5 times these figures. They are estimates: "
            "the number of epochs is decided by early stopping.")
        say("   The run can be stopped for good at any point after the first line. The paper then reports, for "
            "each network, the number of training seeds that were run.")
    return out


def pack(work: Path, name: str, extra: tuple[Path, ...] | list[Path] = ()) -> list[Path]:
    """Zip what has to be sent, in parts small enough to attach to a message."""
    keep: list[tuple[Path, str]] = []
    for pat in ("STATUS.json", "JOURNAL_STATUS.json", "WEIGHTS.json", "fracatlas_copy_check.json",
                "external_cache_record.json", "external_dataset.csv", "configs/*.yaml", "logs/*.log",
                "logs/*.txt", "*/metrics/*.json", "*/logs/*.log", "*/predictions/*.csv", "*/figures/*",
                "gradcam/*"):
        keep += [(f, (Path("results") / f.relative_to(work)).as_posix())
                 for f in sorted(work.glob(pat)) if f.is_file()]
    keep += [(f, (Path("results") / "local" / f.name).as_posix()) for f in extra if f.exists()]
    for earlier in BASE.glob(f"{name}_*.zip"):          # only the newest set is kept: nothing to mix up
        try:
            earlier.unlink()
        except OSError:
            pass
    stamp = time.strftime("%Y%m%d_%H%M")
    bundles: list[Path] = []
    z = None
    for f, arc in keep:
        if z is None or z.fp.tell() > PART_BYTES:
            if z is not None:
                z.close()
            bundles.append(BASE / f"{name}_{stamp}_part{len(bundles) + 1}.zip")
            z = zipfile.ZipFile(bundles[-1], "w", zipfile.ZIP_DEFLATED)
        z.write(f, arc)
    if z is not None:
        z.close()
    model = work / "fracatlas_efficientnet_b0" / "efficientnet_b0_best.pt"
    if model.exists():
        bundles.append(BASE / f"{name}_{stamp}_model.zip")
        with zipfile.ZipFile(bundles[-1], "w", zipfile.ZIP_DEFLATED) as zm:
            zm.write(model, "results/fracatlas_efficientnet_b0/efficientnet_b0_best.pt")
    say("")
    for b in bundles:
        say(f"   {b.name}   {b.stat().st_size / 1e6:.1f} MB")
    return bundles


def write_status(work: Path, rc, t0: float, frac=None, ext=None, kind: str = "run", more: dict | None = None) -> None:
    work.mkdir(parents=True, exist_ok=True)
    version = REPO / "CODE_VERSION.txt"
    code = version.read_text(encoding="utf-8").strip() if version.exists() else "unknown"
    status = {"code_commit": code, "pipeline_exit_status": rc, "kind": kind,
              "smoke_test_on_synthetic_data": kind == "check", "selftest_epochs": SELFTEST_EPOCHS,
              "where": "local computer", "fracatlas_root": str(frac), "grazpedwri_root": str(ext),
              "seeds": SEEDS, "hours_this_start": round((time.time() - t0) / 3600, 3),
              "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **environment(), **(more or {})}
    try:
        status["pip_freeze"] = subprocess.run([PY, "-m", "pip", "freeze"], capture_output=True, text=True,
                                              encoding="utf-8", errors="replace").stdout.splitlines()
    except Exception as e:
        status["pip_freeze_error"] = repr(e)
    (work / "STATUS.json").write_text(json.dumps(status, indent=1), encoding="utf-8")


# -------------------------------------------------------------------- commands
def cmd_check() -> None:
    global LOG
    t0 = time.time()
    keep_awake()
    CHECK.mkdir(parents=True, exist_ok=True)
    LOG = CHECK / "console_log.txt"
    say(f"\n===== check started {time.strftime('%Y-%m-%d %H:%M')} =====")
    env = environment()
    say("THIS COMPUTER")
    for k, v in env.items():
        say(f"   {k}: {v}")
    if "import_error" in env:
        stop("A Python package is missing: " + env["import_error"] + ". Start 1_CHECK.bat again; if the "
             "message repeats, send the file check\\console_log.txt.")
    problems: list[str] = []
    notes: list[str] = []
    more: dict = {}

    say("\nSTEP 1 of 6: the code's own tests (a few minutes, nothing is shown meanwhile)")
    log = CHECK / "pytest_report.txt"
    with open(log, "w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run([PY, "-m", "pytest", "tests/", "-q", "--no-header", "-p", "no:cacheprovider",
                                 "-o", "faulthandler_timeout=600"], cwd=REPO, env=ENV, stdout=fh,
                                stderr=subprocess.STDOUT, timeout=TEST_SUITE_MINUTES * 60).returncode
        except subprocess.TimeoutExpired:
            rc = -1
            fh.write(f"\nNOT FINISHED after {TEST_SUITE_MINUTES} minutes: stopped\n")
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    more["test_suite_summary"] = tail[0].strip(" =") if tail else None
    say("   " + (tail[0] if tail else "no output"))
    if rc == -1:
        problems.append(f"the tests did not finish within {TEST_SUITE_MINUTES} minutes and were stopped")
    elif rc != 0:
        problems.append("some tests failed on this computer (details in check\\pytest_report.txt)")

    say("\nSTEP 2 of 6: rehearsal of the whole study on small synthetic images (5 to 15 minutes)")
    syn = CHECK / "synthetic"
    if not (syn / "FracAtlas").exists():
        subprocess.run([PY, "scripts/make_synthetic_data.py", "--out", str(syn), "--kaggle-layout"],
                       cwd=REPO, env=ENV, check=True, stdout=subprocess.DEVNULL)
    work = CHECK / "results"
    version = REPO / "CODE_VERSION.txt"
    code = version.read_text(encoding="utf-8").strip() if version.exists() else "unknown"
    if work.exists() and read_json(work / "STATUS.json").get("code_commit") != code:
        say("   (the rehearsal of an earlier version of the code is discarded)")
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(CHECK / "cache", ignore_errors=True)
    rc_smoke = stream([PY, "scripts/run_journal.py", "--frac-root", str(syn / "FracAtlas"),
                       "--ext-root", str(syn / "GRAZPEDWRI-DX"), "--work", str(work),
                       "--cache-dir", str(CHECK / "cache"), "--smoke", "--skip-tests", "--seeds", "43",
                       "--num-workers", "0", "--time-budget-hours", "1000"], work)
    js = read_json(work / "JOURNAL_STATUS.json")
    bad = [s["stage"] for s in js.get("stages", []) if s.get("state") in ("failed", "skipped")]
    finished = any(s["stage"] == "run" for s in js.get("stages", []))
    if rc_smoke != 0 or bad or not finished:
        problems.append("the rehearsal did not complete: " + (", ".join(bad) or f"exit status {rc_smoke}"))
    else:
        say("   rehearsal complete: every stage ran")

    say("\nSTEP 3 of 6: download of the ImageNet weights (about 650 MB, once)")
    stream([PY, "scripts/get_pretrained_weights.py", "--out", str(WEIGHTS)])
    wj = WEIGHTS / "WEIGHTS.json"
    rec = read_json(wj)
    missing = [a for a in ARCHS if not (rec.get(a) or {}).get("weights_path")]
    if missing:
        problems.append("ImageNet weights not downloaded for " + ", ".join(missing)
                        + " (Internet connection? Start the check again: the download continues where it stopped)")
    else:
        say("   weights of the three networks are on disk and verified")
    if wj.exists():
        shutil.copy(wj, CHECK / "WEIGHTS.json")

    say("\nSTEP 4 of 6: the two data sets")
    frac = ext = None
    try:
        frac, ext = locate_data()
    except Stop as e:
        say("   " + str(e))
        problems.append("the data sets are not ready: " + str(e))
    describe_data_folder(CHECK / "data_layout.txt")

    say("\nSTEP 5 of 6: reading the data sets as the study will read them (a few minutes)")
    probe = CHECK / "data_probe.json"
    probe.unlink(missing_ok=True)                           # never the answer of an earlier check
    if frac is not None:
        rc = stream([PY, "scripts/probe_datasets.py", "--frac-root", str(frac), "--ext-root", str(ext),
                     "--scratch", str(CHECK / "probe"), "--out", str(probe), "--sample", "200"])
        pj = read_json(probe)
        problems += ["data: " + p for p in pj.get("problems", [])]
        notes += pj.get("notes", [])
        if rc != 0 and not pj.get("problems"):
            problems.append(f"the data probe stopped with exit status {rc} (see check\\console_log.txt)")
    else:
        say("   skipped: the data sets were not found")

    say("\nSTEP 6 of 6: speed of this computer (2 to 5 minutes)")
    more["speed"] = measure_speed()
    if free_gb(BASE) < 6:
        problems.append(f"only {free_gb(BASE):.1f} GB of disk space are free; the run needs about 6 GB "
                        "(the zip files in the data folder can be deleted once they are unpacked)")

    write_status(work, rc_smoke, t0, frac, ext, kind="check", more=more)
    report = CHECK / "CHECK_REPORT.txt"
    lines = (["CHECK REPORT " + time.strftime("%Y-%m-%d %H:%M"), ""] + [f"{k}: {v}" for k, v in env.items()]
             + ["", f"code: {code}", f"tests: {more.get('test_suite_summary')}", f"FracAtlas: {frac}",
                f"GRAZPEDWRI-DX: {ext}",
                f"estimated hours for the whole study: {more['speed'].get('estimated_hours_total')}",
                f"milestones (hours): {more['speed'].get('milestones_hours')}", "",
                "RESULT: " + ("READY FOR 2_RUN.bat" if not problems else "NOT READY")]
             + ["  problem: " + p for p in problems] + ["  note: " + n for n in notes])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("\n" + "=" * 78)
    if problems:
        say("NOT READY. Problems:")
        for p in problems:
            say("  - " + p)
    else:
        say("EVERYTHING WORKED. You can start 2_RUN.bat.")
    for n in notes:
        say("  note: " + n)
    pack(work, "check_for_claude", extra=[report, log, CHECK / "WEIGHTS.json", CHECK / "data_probe.json",
                                          CHECK / "data_layout.txt", LOG])
    say("")
    if problems:
        say("Send the file(s) listed above in the chat. Do not start 2_RUN.bat yet.")
    else:
        say("Start 2_RUN.bat now, and send the file(s) listed above in the chat as well: the external data set")
        say("is not used during the first day of the run, so a remark on it reaches you in time.")
    say(f"They are in {BASE}")
    say("=" * 78)


def cmd_run() -> None:
    global LOG
    t0 = time.time()
    keep_awake()
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    LOG = WORK / "logs" / "local_console.txt"
    say(f"\n===== run started {time.strftime('%Y-%m-%d %H:%M')} =====")
    say("Looking for the data sets")
    frac, ext = locate_data()
    if free_gb(BASE) < 6:
        stop(f"Only {free_gb(BASE):.1f} GB of disk space are free. The run needs about 6 GB. "
             "You can delete the zip files in the data folder once they are unpacked.")
    say(f"\nFracAtlas:      {frac}\nGRAZPEDWRI-DX:  {ext}\nresults folder: {WORK}\n")
    say("Keep the computer plugged in, with the lid open. To stop: press Ctrl+C once, or close this window.")
    say("To continue after any stop: start 2_RUN.bat again. Finished work is not repeated.")
    say("Order: first the primary analysis (three networks, training seed 42), then the further training seeds,")
    say("one network after the other. A line starting with MILESTONE marks the end of each part.\n")
    cmd = [PY, "scripts/run_journal.py", "--frac-root", str(frac), "--ext-root", str(ext), "--work", str(WORK),
           "--weights-dir", str(WEIGHTS), "--cache-dir", str(CACHE), "--num-workers", "0", "--skip-tests",
           "--time-budget-hours", "100000", "--seeds",
           *(os.environ.get("FRACTURE_CDSS_SELFTEST_SEEDS", "43").split() if SELFTEST_EPOCHS else SEEDS)]
    if SELFTEST_EPOCHS:
        cmd += ["--epochs", SELFTEST_EPOCHS, "--head-only-epochs", "1"]
    rc = None
    interrupted = False
    try:
        rc = stream(cmd, WORK)
    except KeyboardInterrupt:
        interrupted = True
        say("\nstopped by the user; the work done so far is kept")
    js = read_json(WORK / "JOURNAL_STATUS.json")
    done = (not interrupted) and any(s["stage"] == "run" for s in js.get("stages", []))
    bad = [s for s in js.get("stages", []) if s.get("state") in ("failed", "skipped")]
    write_status(WORK, rc, t0, frac, ext, more={"run_finished": done})
    say("\n" + "=" * 78)
    if not done:
        say("THE RUN IS NOT FINISHED. Start 2_RUN.bat again to continue.")
    elif bad:
        say("FINISHED, but these stages did not complete:")
        for s in bad:
            say(f"   {s['stage']} | {s['state']} | {s.get('reason', '')}")
    else:
        say("FINISHED. Every stage completed.")
    pack(WORK, "results_for_claude" + ("_SELFTEST" if SELFTEST_EPOCHS else ""),
         extra=[CHECK / "pytest_report.txt", CHECK / "CHECK_REPORT.txt", CHECK / "data_probe.json"])
    if done:
        say(f"\nSend ALL the files listed above in the chat. They are in {BASE}")
    else:
        say(f"\nThe files listed above hold what exists so far (in {BASE}).")
        say("To continue: start 2_RUN.bat again. If you are stopping for good: send ALL of them in the chat.")
    say("=" * 78)


def main() -> None:
    global LOG
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if not (REPO / "src" / "train.py").exists():
            stop(f"The folder {REPO} is missing. Unpack the whole package again.")
        if what == "check":
            cmd_check()
        elif what == "run":
            cmd_run()
        elif what == "pack":
            write_status(WORK, None, time.time())
            pack(WORK, "results_for_claude")
        else:
            say(__doc__)
    except Stop as e:
        say("\n" + "!" * 78 + "\nSTOPPED: " + str(e) + "\n" + "!" * 78)
        raise SystemExit(1)
    except KeyboardInterrupt:
        say("\nstopped by the user")
        raise SystemExit(1)
    except Exception:
        say("\n" + "!" * 78 + "\nUNEXPECTED ERROR. Send this text (it is also in the log file "
            f"{LOG}):\n" + traceback.format_exc() + "!" * 78)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
