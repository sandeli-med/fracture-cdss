"""
Mutation testing for the analysis pipeline.

Rationale
---------
A passing test suite proves only that the tests agree with the code, not that
the code is correct. Mutation testing inverts the question: deliberately inject
a defect, then check whether any test notices. A mutant that survives marks a
class of error the suite cannot detect.

We target defects that would corrupt a reported scientific result rather than
merely crash: leakage between partitions, threshold selection on the wrong
data, an anti-conservative variance estimate, a metric computed from the wrong
confusion-matrix cells. These are the failures that produce a publishable-looking
number that happens to be wrong.

Usage
-----
    python scripts/mutation_test.py                 # full campaign (58 mutants)
    python scripts/mutation_test.py --module statistics
    python scripts/mutation_test.py --json results/metrics/mutation_testing.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Mutant:
    mid: str
    module: str
    description: str
    defect_class: str
    old: str
    new: str


# Each mutant is a defect a careless edit could plausibly introduce.
MUTANTS: list[Mutant] = [
    # ---------------------------------------------------------- partitioning
    Mutant("M01", "dataset.py", "Ignore patient grouping when splitting",
           "Data leakage",
           "use_groups = group_column is not None and group_column in manifest.columns",
           "use_groups = False"),
    Mutant("M02", "dataset.py", "Leakage check always reports clean",
           "Data leakage",
           'report = {"group_column": group_column, "overlaps": {}, "clean": True}',
           'report = {"group_column": group_column, "overlaps": {}, "clean": True}\n    return report'),
    Mutant("M03", "dataset.py", "External fracture class id has no effect",
           "Label corruption",
           "if line.strip() and int(line.split()[0]) == fracture_class_id:",
           "if line.strip() and int(line.split()[0]) >= 0:"),
    Mutant("M04", "dataset.py", "Drop the single-class guard on splits",
           "Silent degenerate split",
           'if part["label"].nunique() < 2:',
           'if False:'),

    # ------------------------------------------------------------ statistics
    Mutant("M05", "statistics.py", "DeLong drops the negative-class covariance",
           "Anti-conservative p-value",
           "delongcov = sx / m + sy / n",
           "delongcov = sx / m"),
    Mutant("M06", "statistics.py", "Bootstrap resamples without replacement",
           "Collapsed confidence interval",
           "rng.choice(pos_idx, len(pos_idx), replace=True)",
           "rng.choice(pos_idx, len(pos_idx), replace=False)"),
    Mutant("M07", "statistics.py", "Bootstrap ignores class stratification",
           "Unstable interval at low prevalence",
           "        idx = np.concatenate([\n            rng.choice(pos_idx, len(pos_idx), replace=True),\n            rng.choice(neg_idx, len(neg_idx), replace=True),\n        ])",
           "        idx = rng.choice(len(y_true), len(y_true), replace=True)"),
    Mutant("M08", "statistics.py", "Youden threshold minimises instead of maximises",
           "Worst-case operating point",
           "return float(thr[int(np.argmax(tpr - fpr))])",
           "return float(thr[int(np.argmin(tpr - fpr))])"),
    Mutant("M09", "statistics.py", "Specificity computed from the wrong cells",
           "Wrong reported metric",
           "spec = tn / (tn + fp) if (tn + fp) else float(\"nan\")",
           "spec = tp / (tp + fn) if (tp + fn) else float(\"nan\")"),
    Mutant("M10", "statistics.py", "McNemar uses the same discordant cell twice",
           "Wrong paired p-value",
           "p = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)",
           "p = float(stats.binomtest(b01, b01 + b01, 0.5).pvalue)"),
    Mutant("M11", "statistics.py", "AUC computed on thresholded labels not scores",
           "Discards ranking information",
           'out["roc_auc"] = float(roc_auc_score(y_true, y_prob))',
           'out["roc_auc"] = float(roc_auc_score(y_true, y_pred))'),
    Mutant("M12", "statistics.py", "AUC reported even for a single-class truth",
           "Undefined metric reported",
           "if len(np.unique(y_true)) == 2:",
           "if True:"),

    # ---------------------------------------------------------------- models
    Mutant("M13", "models.py", "Backbone freezing does nothing",
           "Broken staged transfer learning",
           "if id(p) not in head_params:\n            p.requires_grad = trainable",
           "if id(p) not in head_params:\n            pass"),
    Mutant("M14", "models.py", "Classifier head emits two logits",
           "Shape mismatch with the loss",
           "nn.Linear(hidden, 1),",
           "nn.Linear(hidden, 2),"),
    Mutant("M15", "models.py", "Unknown architecture accepted silently",
           "Silent misconfiguration",
           "if architecture not in SUPPORTED:",
           "if False:"),

    # --------------------------------------------------------- preprocessing
    Mutant("M16", "preprocessing.py", "Z-score does not centre",
           "Wrong input distribution",
           "return (t - mu) / (sd + 1e-8)",
           "return t / (sd + 1e-8)"),
    Mutant("M17", "preprocessing.py", "Training path loses all augmentation",
           "Silent loss of regularisation",
           "if train:",
           "if False:"),
    Mutant("M18", "preprocessing.py", "Anatomically invalid vertical flip added",
           "Invalid augmentation",
           "transforms.RandomHorizontalFlip(p=0.5),",
           "transforms.RandomHorizontalFlip(p=0.5),\n            transforms.RandomVerticalFlip(p=0.5),"),

    # -------------------------------------------------------- explainability
    Mutant("M19", "explainability.py", "Grad-CAM skips the ReLU on the map",
           "Negative evidence shown as salient",
           "cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))",
           "cam = (weights * self._activations).sum(dim=1, keepdim=True)"),
    Mutant("M20", "explainability.py", "Grad-CAM map left unnormalised",
           "Uninterpretable heatmap scale",
           "cam = (cam - cam.min()) / rng if rng > 1e-12 else np.zeros_like(cam)",
           "cam = cam"),
    Mutant("M21", "explainability.py", "In-place activations left enabled",
           "Backward hooks silently fail",
           'if getattr(m, "inplace", False):\n            m.inplace = False\n            changed += 1',
           'if getattr(m, "inplace", False):\n            changed += 1'),
    Mutant("M22", "explainability.py", "Case selection returns best instead of worst error",
           "Failure modes hidden from the figure",
           '"false_negative": pick((y_true == 1) & (pred == 0), y_prob, False),',
           '"false_negative": pick((y_true == 1) & (pred == 0), y_prob, True),'),

    # ---------------------------------------------------------------- config
    Mutant("M23", "config.py", "Unknown config keys silently ignored",
           "Silent misconfiguration",
           "if unknown:",
           "if False:"),
    Mutant("M24", "config.py", "Impossible split fractions accepted",
           "Invalid experiment definition",
           "if cfg.data.val_fraction + cfg.data.test_fraction >= 1:",
           "if False:"),
    # ------------------------------------------------------- training driver
    Mutant("M25", "train.py", "Detected split leakage no longer aborts training",
           "Data leakage",
           'raise RuntimeError(f"Split leakage detected: {leak[\'overlaps\']}")',
           'pass'),
    Mutant("M26", "train.py", "Class weighting silently disabled",
           "Majority-class collapse",
           "pos_w = torch.tensor([(len(yb) - yb.sum()) / yb.sum()], dtype=torch.float32, device=device)",
           "pos_w = None"),
    Mutant("M27", "train.py", "Checkpoint keeps the last epoch, not the best",
           "Wrong model reported",
           "if val_auc > best_auc:",
           "if True:"),
    Mutant("M28", "train.py", "Early stopping never fires",
           "Overfit model selected",
           "if patience >= cfg.train.early_stopping_patience and not in_stage1:",
           "if False:"),

    # ----------------------------------------------------- evaluation driver
    Mutant("M29", "evaluate.py", "Threshold selected on TEST instead of validation",
           "Test-set leakage into the operating point",
           "thr = select_threshold(y_val, p_val, cfg.eval.threshold_strategy,",
           "thr = select_threshold(y_test, p_test, cfg.eval.threshold_strategy,"),
    Mutant("M30", "evaluate.py", "Warm-up passes counted in the latency measurement",
           "Inflated inference time",
           "for _ in range(n_warmup):",
           "for _ in range(0):"),

    # ------------------------------------------------------- external testing
    Mutant("M31", "external_test.py", "External threshold re-tuned instead of frozen",
           "External test degraded to internal",
           'threshold = float(internal["test_metrics"]["threshold"])',
           'threshold = 0.5'),

    # ------------------------------------------------------------- baselines
    Mutant("M32", "baselines.py", "Logistic-regression baseline loses class balancing",
           "Artificially weakened baseline",
           'LogisticRegression(max_iter=2000, class_weight="balanced",',
           'LogisticRegression(max_iter=2000,'),
    Mutant("M33", "baselines.py", "Random-forest baseline loses class balancing",
           "Artificially weakened baseline",
           '("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,\n                                       class_weight="balanced", n_jobs=-1,',
           '("clf", RandomForestClassifier(n_estimators=5, min_samples_leaf=2,\n                                       n_jobs=-1,'),

    # ------------------------------------------------------ reproducibility
    Mutant("M34", "utils.py", "NumPy RNG left unseeded",
           "Non-reproducible run",
           "np.random.seed(seed)",
           "pass"),
    Mutant("M35", "utils.py", "PyTorch RNG left unseeded",
           "Non-reproducible run",
           "torch.manual_seed(seed)",
           "pass"),
    Mutant("M36", "utils.py", "Environment capture omits library versions",
           "Unreproducible environment record",
           '"torch": torch.__version__,',
           '"torch": None,'),

    # ----------------------------------------------------------- figures ----
    Mutant("M37", "figures.py", "ROC curve plots sensitivity on the wrong axis",
           "Mirrored curve",
           "ax.plot(fpr, tpr, lw=1.4,",
           "ax.plot(tpr, fpr, lw=1.4,"),
    Mutant("M38", "figures.py", "Model-comparison bars lose their confidence intervals",
           "Point estimate shown without uncertainty",
           "ax.bar(names, vals, yerr=[los, his], capsize=4,",
           "ax.bar(names, vals, capsize=4,"),
    Mutant("M39", "figures.py", "Confusion-matrix class labels reversed",
           "Transposed matrix",
           "display_labels=list(labels), cmap=\"Blues\",",
           "display_labels=list(reversed(labels)), cmap=\"Blues\","),

    # ---------------------- added in the Nov 2026 review (defects found) ----
    Mutant("M40", "dataset.py", "16-bit radiographs clipped instead of rescaled",
           "Silent image corruption",
           'if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):',
           'if False:'),
    Mutant("M41", "models.py", "VGG16 head flattens 7x7 features instead of GAP",
           "Unequal model capacity",
           "        net.avgpool = nn.AdaptiveAvgPool2d(1)\n        in_f = net.features[-3].out_channels  # 512",
           "        in_f = net.classifier[0].in_features"),
    Mutant("M42", "train.py", "Early stopping allowed during the head-only stage",
           "Fine-tuning silently skipped",
           "early_stopping_patience and not in_stage1:",
           "early_stopping_patience:"),
    Mutant("M43", "evaluate.py", "Paired DeLong/McNemar comparisons never computed",
           "Missing significance tests",
           "    if reference in prob_map and len(prob_map) > 1:",
           "    if False:"),
    Mutant("M44", "statistics.py", "Cluster bootstrap ignores patient groups",
           "Anti-conservative interval",
           "    if groups is not None:\n        return _cluster_bootstrap_ci(",
           "    if False:\n        return _cluster_bootstrap_ci("),
    Mutant("M45", "external_test.py", "External CI computed per image, not per patient",
           "Anti-conservative interval",
           "    ci = bootstrap_ci(y, p, threshold, cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci,\n                      cfg.seed, groups=groups)",
           "    ci = bootstrap_ci(y, p, threshold, cfg.eval.bootstrap_n, cfg.eval.bootstrap_ci,\n                      cfg.seed)"),
    Mutant("M46", "collect_predictions.py", "Predictions of different cases accepted",
           "Invalid paired test",
           "elif key.shape != ref.shape or not (key == ref).all():",
           "elif False:"),

    # ---- added in the Nov 2026 execution audit (defects of the real data) ---
    Mutant("M47", "dataset.py", "Undecodable (truncated) images kept in the manifest",
           "Corrupt inputs enter training",
           '            ok, err = is_readable(root / r["filepath"])\n            if ok:',
           '            ok, err = is_readable(root / r["filepath"])\n            if True:'),
    Mutant("M48", "dataset.py", "FracAtlas labels taken from folders, dataset.csv ignored",
           "Label corruption",
           '                csv_label = {k: int(v) for k, v in zip(meta[idcol], meta["fractured"])}',
           '                csv_label = {}'),
    Mutant("M49", "statistics.py", "High-sensitivity threshold takes the lowest candidate",
           "Degenerate operating point",
           "i = int(np.flatnonzero(tpr >= target - 1e-12)[0])",
           "i = int(np.flatnonzero(tpr >= target - 1e-12)[-1])"),
    Mutant("M50", "evaluate.py", "High-sensitivity operating point selected on TEST",
           "Test-set leakage into the operating point",
           "hs = select_threshold_at_sensitivity(y_val, p_val, HIGH_SENSITIVITY_TARGET)",
           "hs = select_threshold_at_sensitivity(y_test, p_test, HIGH_SENSITIVITY_TARGET)"),
    Mutant("M51", "external_test.py", "Undecodable external image scored as a negative case",
           "Corrupt inputs enter the external estimate",
           'torch.tensor(float("nan"), dtype=torch.float32), path)',
           'torch.tensor(0.0, dtype=torch.float32), path)'),
    Mutant("M52", "train.py", "Training seed also redraws the partition",
           "Seeds scored on different test sets",
           "        manifest, cfg.data.val_fraction, cfg.data.test_fraction,\n        cfg.seed, cfg.data.group_column)",
           "        manifest, cfg.data.val_fraction, cfg.data.test_fraction,\n        (cfg.seed if loader_seed is None else loader_seed), cfg.data.group_column)"),
    Mutant("M53", "dataset.py", "PNG not listed in the external dataset.csv read as negative",
           "Label corruption",
           "                df = df[listed].reset_index(drop=True)",
           "                pass"),
    # M54 used to remove the guard that sends a manifest without multi-image
    # groups to the stratified split. Since the grouped path became stratified
    # too (StratifiedGroupKFold), that mutant is equivalent: it survived the
    # campaign of 18 Nov 2026 (run 3) with an unchanged, stratified split. It
    # now removes the stratification where it lives.
    Mutant("M54", "dataset.py", "Grouped split no longer stratified by label",
           "Prevalence differs between partitions",
           'folds = [te for _, te in sgkf.split(manifest, manifest["label"].to_numpy(),',
           'folds = [te for _, te in sgkf.split(manifest, np.zeros(len(manifest), dtype=int),'),
    Mutant("M55", "dataset.py", "Copies of one radiograph keep separate group keys",
           "Same picture in training and test",
           '                rows[i]["patient_id"] = "dup-" + ids[0]',
           '                pass'),
    Mutant("M56", "train.py", "Split copies of one picture not caught before training",
           "Silent train/test contamination",
           '    if duplicates_grouped and dup["same_picture_pairs"]:',
           '    if False:'),
    Mutant("M57", "dataset.py", "Identical hash taken as the same picture without correlation",
           "Different patients reported as copies",
           "            if float(thumbs[i] @ thumbs[k]) / thumbs.shape[1] >= min_corr:",
           "            if dist[j] == 0 or float(thumbs[i] @ thumbs[k]) / thumbs.shape[1] >= min_corr:"),
    Mutant("M58", "train.py", "Pre-training guard counts hash collisions as copies",
           "Real run stopped by different patients with similar layouts",
           '    if duplicates_grouped and dup["same_picture_pairs"]:',
           '    if duplicates_grouped and dup["identical_hash_pairs"]:'),
]


def run_suite(timeout: int = 300) -> tuple[bool, float]:
    """Return (all_passed, seconds). -x stops at the first failure.

    No bytecode is written while a mutant is in place (see ``restore_file``).
    """
    t0 = time.perf_counter()
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-x", "-q", "--no-header",
         "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return r.returncode == 0, time.perf_counter() - t0


def purge_bytecode(src: Path) -> int:
    """Delete the cached bytecode of one source file."""
    n = 0
    for pyc in (src.parent / "__pycache__").glob(f"{src.stem}.*.pyc"):
        pyc.unlink()
        n += 1
    return n


def restore_file(backup: Path, src: Path) -> None:
    """Put the original source back AND drop its cached bytecode.

    Python trusts a .pyc whose recorded source mtime (whole seconds) and size
    match the .py file. A mutant of the same length as the original, written
    in the same second as the backup was taken, leaves a .pyc that still
    "matches" the restored file: the mutant then keeps running after it has
    been removed. Found on 18 Nov 2026 when an interrupted campaign was
    resumed and its baseline failed on a mutation (M10) that was no longer in
    the source.
    """
    shutil.move(backup, src)
    purge_bytecode(src)


def count_tests() -> int | None:
    """Number of tests pytest collects, so the paper's count is measured."""
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q",
                        "--no-header", "-p", "no:cacheprovider"],
                       cwd=ROOT, capture_output=True, text=True)
    import re
    m = re.search(r"(\d+) tests? collected", r.stdout)
    return int(m.group(1)) if m else None


def restore_stray_backups() -> int:
    """Undo any mutation left behind by an interrupted run.

    A timeout or SIGKILL can strike between writing a mutant and the finally
    block that restores it, leaving the working tree mutated. Every run starts
    by sweeping for orphaned .bak files so a stale mutation cannot silently
    poison a later campaign.
    """
    n = 0
    for bak in (ROOT / "src").glob("*.bak"):
        restore_file(bak, bak.with_suffix(".py"))
        print(f"  restored orphaned mutation: {bak.with_suffix('.py').name}")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Mutation-test the analysis pipeline")
    ap.add_argument("--module", default=None, help="restrict to one source file")
    ap.add_argument("--json", default="results/metrics/mutation_testing.json")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted campaign from <json>.partial")
    args = ap.parse_args()
    partial = (ROOT / args.json).with_suffix(".partial")

    targets = [m for m in MUTANTS if args.module is None or args.module in m.module]

    if restore_stray_backups():
        print("  (a previous run was interrupted; sources restored)\n")

    print("Baseline: suite must pass on unmutated source.")
    ok, secs = run_suite()
    if not ok:
        print("  BASELINE FAILED. Fix the suite before mutation testing.")
        sys.exit(1)
    print(f"  baseline green in {secs:.1f}s\n")

    records, killed, survived, invalid = [], 0, 0, 0
    if args.resume and partial.exists():
        records = json.loads(partial.read_text())
        killed = sum(r["outcome"] == "killed" for r in records)
        survived = sum(r["outcome"] == "survived" for r in records)
        invalid = sum(r["outcome"] == "invalid" for r in records)
        print(f"  resuming: {len(records)} mutant(s) already decided\n")
    decided = {r["mid"] for r in records}
    for i, m in enumerate(targets, 1):
        if m.mid in decided:
            continue
        src = ROOT / "src" / m.module
        backup = src.with_suffix(".bak")
        shutil.copy2(src, backup)          # keeps the original modification time
        purge_bytecode(src)
        text = src.read_text()
        try:
            if m.old not in text:
                print(f"[{i:2d}/{len(targets)}] {m.mid} INVALID (anchor not found)")
                records.append({**asdict(m), "outcome": "invalid",
                                "note": "anchor string not present in source"})
                invalid += 1
                continue
            src.write_text(text.replace(m.old, m.new, 1))
            passed, secs = run_suite()
            outcome = "survived" if passed else "killed"
            if passed:
                survived += 1
            else:
                killed += 1
            mark = "SURVIVED  <-- gap" if passed else "killed"
            print(f"[{i:2d}/{len(targets)}] {m.mid} {m.module:20s} {mark:18s} "
                  f"({secs:4.1f}s)  {m.description}")
            records.append({**asdict(m), "outcome": outcome,
                            "suite_seconds": round(secs, 2)})
        finally:
            restore_file(backup, src)
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(records))

    total = killed + survived
    score = killed / total if total else 0.0
    by_module: dict[str, dict] = {}
    for r in records:
        if r["outcome"] != "invalid":
            c = by_module.setdefault(r["module"], {"killed": 0, "total": 0})
            c["total"] += 1
            c["killed"] += r["outcome"] == "killed"
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "python": sys.version.split()[0],
        "tests_in_suite": count_tests(),
        "modules": len(by_module),
        "by_module": by_module,
        "mutants_total": len(targets),
        "valid": total,
        "invalid_anchors": invalid,
        "killed": killed,
        "survived": survived,
        "mutation_score": round(score, 4),
        "survivors": [r["mid"] for r in records if r["outcome"] == "survived"],
        "by_defect_class": {},
        "records": records,
    }
    for r in records:
        if r["outcome"] == "invalid":
            continue
        c = summary["by_defect_class"].setdefault(
            r["defect_class"], {"killed": 0, "survived": 0})
        c[r["outcome"]] += 1

    out = ROOT / args.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    partial.unlink(missing_ok=True)

    print(f"\n{'='*66}")
    print(f"  mutants injected : {total}")
    print(f"  killed           : {killed}")
    print(f"  survived         : {survived}")
    print(f"  mutation score   : {score:.1%}")
    if summary["survivors"]:
        print(f"  survivors        : {', '.join(summary['survivors'])}")
    print(f"{'='*66}")
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
