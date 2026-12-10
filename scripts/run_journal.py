"""Journal run: every experiment of the manuscript, in order of need.

Order: what the paper cannot do without comes first (primary seed of the three
networks, classical baselines, paired statistics, external test), then the
figures and the Grad-CAM analyses, then the further training seeds. A failed
stage is recorded and the run goes on with every stage that does not depend on
it; nothing is ever filled in for a stage that did not run. The status of
every stage is written to <work>/JOURNAL_STATUS.json after each stage.

    python scripts/run_journal.py --frac-root /data/FracAtlas \
        --ext-root /data/GRAZPEDWRI-DX --work results

``--epochs`` and ``--head-only-epochs`` exist for self-tests only. A run that
uses them is marked ``protocol_overrides`` in the status file and must never
be reported.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
ARCHS = ("efficientnet_b0", "resnet50", "vgg16")
PY = sys.executable


def discover_yolo_labels(root: Path, class_name: str = "fracture", default_class: int = 3) -> dict | None:
    """Find the YOLO label files below ``root`` and the id of ``class_name``.

    The folder is the one called ``labels`` that holds the most ``.txt`` files,
    counted with its sub-folders (some copies split them into train, valid and
    test). The class id is read from a meta.yaml or data.yaml next to it when
    there is one (a ``names`` list or mapping); otherwise the default is used
    and the result says so.
    """
    best = None
    for d in sorted(Path(root).rglob("labels")):
        if d.is_dir():
            n = sum(1 for _ in d.rglob("*.txt"))
            if n and (best is None or n > best[1]):
                best = (d, n)
    if best is None:
        return None
    d, n = best
    cls, how = default_class, f"default class id {default_class} (no meta.yaml found)"
    for meta in (d.parent / "meta.yaml", d.parent / "data.yaml", d.parent.parent / "meta.yaml",
                 d.parent.parent / "data.yaml"):
        if meta.exists():
            try:
                names = (yaml.safe_load(meta.read_text(encoding="utf-8", errors="replace")) or {}).get("names")
            except yaml.YAMLError:
                names = None
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names)]
            if isinstance(names, list) and class_name in names:
                cls, how = names.index(class_name), f"'{class_name}' in {meta.name}: {names}"
            else:
                how = f"default class id {default_class} ({meta.name} names no class '{class_name}': {names})"
            break
    return {"labels_dir": str(d), "label_files": n, "class_id": cls, "class_id_source": how}


def seed_plan(archs, seeds) -> list[tuple[str, int]]:
    """Order of the further trainings: every seed of the first network, then
    every seed of the second, and so on. The networks come in the order given
    (the primary network first, the costliest last), so a run that has to be
    stopped for lack of time holds complete sets of seeds for the networks it
    reached, not an incomplete set for every network. The trainings are
    independent of each other: the order changes no result."""
    return [(a, seed) for a in archs for seed in seeds]


class Journal:
    def __init__(self, work: Path, budget_h: float):
        self.work = work
        self.t0 = time.time()
        self.budget_h = budget_h
        self.status_file = work / "JOURNAL_STATUS.json"
        self.console = work / "logs" / "journal_console.log"
        self.console.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(self.status_file.read_text(encoding="utf-8")) if self.status_file.exists() else {}
        # The closing record of an earlier start says nothing about this one.
        stages = [s for s in prev.get("stages", []) if s["stage"] != "run"]
        self.status = {"stages": stages, "notes": prev.get("notes", {}),
                       "starts": int(prev.get("starts", 0)) + 1,
                       "hours_of_earlier_starts": round(float(prev.get("hours_of_earlier_starts", 0.0))
                                                        + float(prev.get("elapsed_hours", 0.0)), 3)}

    def hours(self) -> float:
        return (time.time() - self.t0) / 3600

    def say(self, text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{self.hours():.2f}h] {text}"
        print(line, flush=True)
        with open(self.console, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(line + "\n")

    def record(self, name: str, state: str, **extra) -> None:
        self.status["stages"] = [s for s in self.status["stages"] if s["stage"] != name]
        self.status["stages"].append({"stage": name, "state": state, **extra})
        self.status["elapsed_hours"] = round(self.hours(), 3)
        # Written under another name first: a stop during the write must not
        # leave an unreadable status file for the next start.
        tmp = self.status_file.with_name(self.status_file.name + ".tmp")
        tmp.write_text(json.dumps(self.status, indent=1), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(tmp, self.status_file)
                break
            except PermissionError:                 # Windows: file held by another program
                if attempt == 19:
                    raise
                time.sleep(0.5)

    def stage(self, name: str, sentinel: Path | None, cmd: list[str], needs: tuple[Path, ...] = (),
              over_budget_ok: bool = True) -> bool:
        """Run one stage. True when its output exists afterwards."""
        if sentinel is not None and sentinel.exists():
            self.say(f"[skip] {name}: already done")
            self.record(name, "already done")
            return True
        missing = [str(n) for n in needs if not n.exists()]
        if missing:
            self.say(f"[skip] {name}: needs {missing[0]}")
            self.record(name, "skipped", reason=f"missing input {missing[0]}")
            return False
        if not over_budget_ok and self.hours() > self.budget_h:
            self.say(f"[skip] {name}: time budget of {self.budget_h} h used up")
            self.record(name, "skipped", reason="time budget")
            return False
        self.say(f"=== {name}")
        t = time.time()
        with open(self.console, "a", encoding="utf-8", errors="replace") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode
        ok = rc == 0 and (sentinel is None or sentinel.exists())
        self.say(f"[{'ok' if ok else 'FAILED'}] {name} in {(time.time() - t) / 60:.1f} min")
        self.record(name, "ok" if ok else "failed", returncode=rc, minutes=round((time.time() - t) / 60, 2))
        if not ok:
            tail = self.console.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
            print("\n".join("    | " + line for line in tail), flush=True)
        return ok


def make_config(base_yaml: Path, dest: Path, *, data_root: Path, output_dir: Path,
                weights_path: str | None, num_workers: int | None,
                epochs: int | None, head_only: int | None) -> Path:
    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    cfg["data"]["root"] = str(data_root)
    cfg["output_dir"] = str(output_dir)
    if weights_path:
        cfg["model"]["weights_path"] = weights_path
    if num_workers is not None:
        cfg["train"]["num_workers"] = int(num_workers)
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)
    if head_only is not None:
        cfg["train"]["head_only_epochs"] = int(head_only)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac-root", required=True)
    ap.add_argument("--ext-root", default=None, help="GRAZPEDWRI-DX root (any layout); omit to skip")
    ap.add_argument("--work", default="results")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--archs", nargs="+", default=list(ARCHS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[43, 44, 45, 46])
    ap.add_argument("--time-budget-hours", type=float, default=10.0)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, tiny networks, no weights")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="SELF-TEST ONLY")
    ap.add_argument("--head-only-epochs", type=int, default=None, help="SELF-TEST ONLY")
    args = ap.parse_args()
    # Every stage is a child process: text as UTF-8 on every platform, and
    # figures drawn without a display.
    for key, value in (("PYTHONUTF8", "1"), ("PYTHONIOENCODING", "utf-8"), ("MPLBACKEND", "Agg")):
        os.environ.setdefault(key, value)

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    frac = Path(args.frac_root).resolve()
    ext = Path(args.ext_root).resolve() if args.ext_root else None
    weights_dir = Path(args.weights_dir).resolve()
    J = Journal(work, args.time_budget_hours)
    prefix = "smoke" if args.smoke else "fracatlas"
    overrides = {k: v for k, v in (("epochs", args.epochs), ("head_only_epochs", args.head_only_epochs)) if v is not None}
    J.status["notes"].update(
        smoke_test_on_synthetic_data=bool(args.smoke), protocol_overrides=overrides or None,
        archs_requested=list(args.archs), further_seeds_requested=list(args.seeds),
        frac_root=str(frac), ext_root=str(ext) if ext else None,
        started=time.strftime("%Y-%m-%d %H:%M:%S %z"))
    J.say(f"journal run | work {work} | smoke {args.smoke} | overrides {overrides or 'none'}")

    # ---- 0. test suite, weights, which FracAtlas copy --------------------
    if not args.skip_tests:
        J.stage("test suite", None, [PY, "-m", "pytest", "tests/", "-q", "--no-header",
                                     "-p", "no:cacheprovider"])
        import re
        tail = J.console.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]
        J.status["notes"]["test_suite_summary"] = next(
            (line.strip(" =|") for line in reversed(tail) if re.search(r"\d+ (passed|failed|error)", line)), None)
    weights: dict[str, str | None] = {a: None for a in args.archs}
    if not args.smoke:
        J.stage("pretrained weights", None,
                [PY, "scripts/get_pretrained_weights.py", "--out", str(weights_dir), "--archs", *args.archs])
        wj = weights_dir / "WEIGHTS.json"
        rec = json.loads(wj.read_text(encoding="utf-8")) if wj.exists() else {}
        for a in args.archs:
            weights[a] = (rec.get(a) or {}).get("weights_path")
        if wj.exists():
            shutil.copy(wj, work / "WEIGHTS.json")
        J.stage("which FracAtlas copy", work / "fracatlas_copy_check.json",
                [PY, "scripts/fracatlas_fingerprint.py", "--root", str(frac),
                 "--check", "data/fracatlas_reference_fingerprint.json",
                 "--out", str(work / "fracatlas_copy_check.json")])
        for a in args.archs:
            if not weights[a]:
                why = ((rec.get(a) or {}).get("error") or "not obtained")[:160]
                J.say(f"NO ImageNet weights for {a}: it is not trained (a network without them "
                      f"would not be the model of the paper). {why}")
                J.record(f"train {a}", "skipped", reason=f"no ImageNet weights: {why}")
    archs = [a for a in args.archs if args.smoke or weights[a]]
    J.status["notes"]["archs_with_weights"] = archs

    def cfg_for(arch: str, seed: int | None = None) -> tuple[Path, Path]:
        out = work / (f"{prefix}_{arch}" + (f"_seed{seed}" if seed is not None else ""))
        base = REPO / "configs" / (f"smoke_{arch}.yaml" if args.smoke else f"fracatlas_{arch}.yaml")
        dest = work / "configs" / (f"{arch}" + (f"_seed{seed}" if seed is not None else "") + ".yaml")
        make_config(base, dest, data_root=frac, output_dir=out, weights_path=weights.get(arch),
                    num_workers=args.num_workers, epochs=args.epochs, head_only=args.head_only_epochs)
        return dest, out

    # ---- 1. primary seed --------------------------------------------------
    trained: dict[str, tuple[Path, Path]] = {}
    for a in archs:
        cfg, out = cfg_for(a)
        if J.stage(f"train {a}", out / "metrics" / f"{a}_training.json",
                   [PY, "-m", "src.train", "--config", str(cfg), "--resume"]):
            trained[a] = (cfg, out)
            (out / f"{a}_last.pt").unlink(missing_ok=True)
    if not trained:
        J.say("no network was trained: nothing further can run")
        J.record("run", "failed", reason="no network trained")
        return
    ref = "efficientnet_b0" if "efficientnet_b0" in trained else next(iter(trained))
    ref_cfg, ref_out = trained[ref]
    J.status["notes"]["reference_model"] = ref
    J.stage("collect predictions and classical baselines", ref_out / "predictions" / "all.csv",
            [PY, "-m", "src.collect_predictions", "--config", str(ref_cfg), "--cnn-dirs",
             *[str(o) for _, o in trained.values()]])
    J.stage("metrics, intervals, paired tests", ref_out / "metrics" / "all_models.json",
            [PY, "-m", "src.evaluate", "--config", str(ref_cfg),
             "--predictions", str(ref_out / "predictions" / "all.csv")],
            needs=(ref_out / "predictions" / "all.csv",))

    # ---- 2. external cohort: decode once, then test every frozen model ----
    cache = None
    if ext is not None:
        size = yaml.safe_load(ref_cfg.read_text(encoding="utf-8"))["data"]["image_size"]
        cache = Path(args.cache_dir).resolve() if args.cache_dir else work / "_external_cache"
        done = cache / "DONE"
        if J.stage("decode the external cohort once", done,
                   [PY, "scripts/cache_external.py", "--src-root", str(ext), "--out", str(cache),
                    "--image-size", str(size), "--workers", str(os.cpu_count() or 2)]):
            shutil.copy(cache / "CACHE_RECORD.json", work / "external_cache_record.json")
            shutil.copy(cache / "dataset.csv", work / "external_dataset.csv")
        else:
            cache = None

    def external(a: str, cfg: Path, out: Path, eval_json: Path, label: str) -> bool:
        return J.stage(f"external test {label}", out / "metrics" / "external_grazpedwri_eval.json",
                       [PY, "-m", "src.external_test", "--config", str(cfg),
                        "--checkpoint", str(out / f"{a}_best.pt"), "--external-root", str(cache),
                        "--internal-eval", str(eval_json)],
                       needs=(out / f"{a}_best.pt", eval_json))

    if cache is not None:
        for a, (cfg, out) in trained.items():
            external(a, cfg, out, ref_out / "metrics" / f"{a}_eval.json", a)

    # ---- 3. figures, latency, Grad-CAM ------------------------------------
    J.stage("figures and CPU latency", ref_out / "metrics" / "inference_timing.json",
            [PY, "scripts/generate_figures.py", "--config", str(ref_cfg)],
            needs=(ref_out / "predictions" / "all.csv",))
    gdir = work / "gradcam"
    yolo_int = frac / "Annotations" / "YOLO"
    for a, (cfg, out) in trained.items():
        cmd = [PY, "scripts/gradcam_analysis.py", "--config", str(cfg),
               "--checkpoint", str(out / f"{a}_best.pt"),
               "--predictions", str(ref_out / "predictions" / "all.csv"), "--model", a, "--split", "test",
               "--threshold-from", str(ref_out / "metrics" / f"{a}_eval.json"),
               "--out", str(gdir), "--tag", "internal"]
        if yolo_int.is_dir():
            cmd += ["--labels-dir", str(yolo_int), "--label-class", "0"]
        if a != ref:
            cmd.append("--no-cases")
        sentinel = gdir / (f"internal_{a}_localisation_summary.json" if yolo_int.is_dir()
                           else f"internal_{a}_cases.json")
        if a != ref and not yolo_int.is_dir():
            continue
        J.stage(f"Grad-CAM internal {a}", sentinel, cmd,
                needs=(out / f"{a}_best.pt", ref_out / "metrics" / f"{a}_eval.json"))
    if cache is not None:
        yolo_ext = discover_yolo_labels(ext)
        J.status["notes"]["external_boxes"] = yolo_ext
        for a, (cfg, out) in trained.items():
            cmd = [PY, "scripts/gradcam_analysis.py", "--config", str(cfg),
                   "--checkpoint", str(out / f"{a}_best.pt"),
                   "--predictions", str(out / "predictions" / "external_grazpedwri_predictions.csv"),
                   "--threshold-from", str(ref_out / "metrics" / f"{a}_eval.json"),
                   "--out", str(gdir), "--tag", "external", "--orig-root", str(ext)]
            if yolo_ext:
                cmd += ["--labels-dir", yolo_ext["labels_dir"], "--label-class", str(yolo_ext["class_id"])]
            if a != ref:
                cmd.append("--no-cases")
            sentinel = gdir / (f"external_{a}_localisation_summary.json" if yolo_ext
                               else f"external_{a}_cases.json")
            if a != ref and not yolo_ext:
                continue
            J.stage(f"Grad-CAM external {a}", sentinel, cmd,
                    needs=(out / f"{a}_best.pt",
                           out / "predictions" / "external_grazpedwri_predictions.csv"))

    # ---- 4. further training seeds, same partition ------------------------
    plan = seed_plan(trained, args.seeds)
    if plan:
        J.say("MILESTONE: the primary analysis (training seed 42) is complete for "
              + ", ".join(trained) + ". What follows adds further training seeds only.")
    for k, (a, seed) in enumerate(plan):
        base_cfg, _ = trained[a]
        cfg, out = cfg_for(a, seed)
        label = f"{a} seed {seed}"
        if J.stage(f"train {label}", out / "metrics" / f"{a}_training.json",
                   [PY, "-m", "src.train", "--config", str(base_cfg), "--seed", str(seed),
                    "--output-suffix", f"seed{seed}", "--resume"], over_budget_ok=False):
            (out / f"{a}_last.pt").unlink(missing_ok=True)
            J.stage(f"metrics {label}", out / "metrics" / f"{a}_eval.json",
                    [PY, "-m", "src.evaluate", "--config", str(cfg),
                     "--predictions", str(out / "predictions" / f"{a}.csv")])
            tested = cache is None or external(a, cfg, out, out / "metrics" / f"{a}_eval.json", label)
            if tested:                              # a model whose external test failed is kept for a retry
                (out / f"{a}_best.pt").unlink(missing_ok=True)
        if k + 1 == len(plan) or plan[k + 1][0] != a:           # the last seed of this network
            done = [sd for sd in args.seeds if (cfg_for(a, sd)[1] / "metrics" / f"{a}_eval.json").exists()]
            J.say(f"MILESTONE: {a} has {1 + len(done)} of {1 + len(args.seeds)} training seeds.")

    failed = [s["stage"] for s in J.status["stages"] if s["state"] == "failed"]
    skipped = [s["stage"] for s in J.status["stages"] if s["state"] == "skipped"]
    J.status["notes"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    J.record("run", "complete" if not failed and not skipped else "incomplete",
             failed=failed, skipped=skipped)
    J.say(f"finished: {len(failed)} failed, {len(skipped)} skipped, {J.hours():.2f} h")


if __name__ == "__main__":
    main()
