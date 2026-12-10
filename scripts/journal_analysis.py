"""Every analysis of ANALYSIS_PLAN.md that the training pipeline does not write itself.

Reads a results folder produced by scripts/run_journal.py and writes
<results>/journal_summary.json: seed variability, external paired comparisons
(patient-level bootstrap), calibration, the pre-specified subgroups, the
shortcut analysis, and Grad-CAM localisation with intervals. Values that the
pipeline already computed (primary metrics and their intervals) are copied
from its own files and recomputed here as a cross-check; a disagreement stops
the script.

    python scripts/journal_analysis.py --results results \
        --fracatlas-csv /data/FracAtlas/dataset.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import grazpedwri_columns, read_metadata_table  # noqa: E402
from src.statistics import (bootstrap_ci, compute_metrics, delong_roc_test, mcnemar_test,  # noqa: E402
                            select_threshold, select_threshold_at_sensitivity)

CNNS = ("efficientnet_b0", "resnet50", "vgg16")
N_BOOT = 2000
SEED = 42
MIN_PER_CLASS = 10


# ------------------------------------------------------------------ helpers
def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def spread(values) -> dict:
    """Mean, range and values over training seeds. A standard deviation is
    given from three seeds on (analysis plan, amendment of 29 November 2026):
    from two values it is not a description of variability."""
    a = np.asarray(list(values), dtype=float)
    return {"n": int(len(a)), "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)) if len(a) >= 3 else None,
            "min": float(a.min()), "max": float(a.max()), "values": [float(v) for v in a]}


def operating_metrics(y, p, thr) -> dict:
    """compute_metrics plus the negative predictive value and the four counts."""
    m = compute_metrics(np.asarray(y), np.asarray(p), float(thr))
    yb = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((yb == 1) & (pred == 1)).sum())
    tn = int(((yb == 0) & (pred == 0)).sum())
    fp = int(((yb == 0) & (pred == 1)).sum())
    fn = int(((yb == 1) & (pred == 0)).sum())
    m.update(tp=tp, tn=tn, fp=fp, fn=fn, npv=(tn / (tn + fn)) if (tn + fn) else None,
             n=int(len(yb)), n_positive=int(yb.sum()))
    return m


def _group_index(groups) -> list[np.ndarray]:
    order = np.argsort(groups, kind="stable")
    g = np.asarray(groups)[order]
    cuts = np.flatnonzero(g[1:] != g[:-1]) + 1
    return np.split(order, cuts)


def cluster_bootstrap(stat, n: int, groups, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap replicates of ``stat(idx)``; whole groups are resampled when given."""
    rng = np.random.default_rng(seed)
    reps = []
    if groups is None:
        for _ in range(n_boot):
            reps.append(stat(rng.integers(0, n, n)))
    else:
        parts = _group_index(groups)
        for _ in range(n_boot):
            pick = rng.integers(0, len(parts), len(parts))
            reps.append(stat(np.concatenate([parts[i] for i in pick])))
    return np.asarray(reps, dtype=float)


def interval(reps: np.ndarray) -> list[float] | None:
    reps = reps[~np.isnan(reps)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if len(reps) else None


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def auc_difference(y, pa, pb, groups=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """ROC-AUC of a minus ROC-AUC of b on the same cases, bootstrap interval and p value.

    The p value is two-sided: twice the smaller share of replicates on one
    side of zero, never below 1 / (number of replicates + 1).
    """
    y, pa, pb = np.asarray(y).astype(int), np.asarray(pa, float), np.asarray(pb, float)
    reps = cluster_bootstrap(lambda i: _auc(y[i], pa[i]) - _auc(y[i], pb[i]), len(y), groups, n_boot, seed)
    reps = reps[~np.isnan(reps)]
    p = 2 * min((reps <= 0).mean(), (reps >= 0).mean())
    return {"auc_a": _auc(y, pa), "auc_b": _auc(y, pb), "difference": _auc(y, pa) - _auc(y, pb),
            "ci": interval(reps), "p_value": float(max(min(p, 1.0), 1.0 / (len(reps) + 1))),
            "n_boot": int(len(reps)), "resampling_unit": "patient" if groups is not None else "image"}


def calibration(y, p, n_bins: int = 10) -> dict:
    """Brier score, calibration intercept and slope, and a reliability table.

    Slope and intercept: logistic regression of the label on the logit of the
    prediction (perfect calibration: slope 1, intercept 0). Calibration in the
    large: the intercept when the slope is fixed at 1.
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))

    def newton(x, offset):
        beta = np.zeros(x.shape[1])
        for _ in range(100):
            mu = 1 / (1 + np.exp(-(x @ beta + offset)))
            grad = x.T @ (y - mu)
            hess = (x * (mu * (1 - mu))[:, None]).T @ x
            step = np.linalg.solve(hess + 1e-12 * np.eye(len(beta)), grad)
            beta += step
            if np.abs(step).max() < 1e-10:
                break
        return beta

    b = newton(np.column_stack([np.ones_like(z), z]), 0.0)
    a0 = newton(np.ones((len(z), 1)), z)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins, ece = [], 0.0
    for k in range(n_bins):
        m = idx == k
        if m.any():
            bins.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": int(m.sum()),
                         "mean_predicted": float(p[m].mean()), "observed": float(y[m].mean())})
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"brier": float(np.mean((p - y) ** 2)), "intercept": float(b[0]), "slope": float(b[1]),
            "calibration_in_the_large": float(a0[0]), "expected_calibration_error": float(ece),
            "mean_predicted": float(p.mean()), "prevalence": float(y.mean()), "bins": bins}


def subgroup_row(y, p, thr, groups, label: str, n_boot: int = N_BOOT) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    pred = (p >= thr).astype(int)
    row = {"subgroup": label, "n": int(len(y)), "n_fractured": int(y.sum()),
           "n_patients": int(len(np.unique(groups))) if groups is not None else None,
           "prevalence": float(y.mean()) if len(y) else None,
           "sensitivity": float(pred[y == 1].mean()) if y.sum() else None,
           "specificity": float(1 - pred[y == 0].mean()) if (y == 0).sum() else None,
           "roc_auc": None, "roc_auc_ci": None}
    if y.sum() >= MIN_PER_CLASS and (y == 0).sum() >= MIN_PER_CLASS:
        row["roc_auc"] = _auc(y, p)
        row["roc_auc_ci"] = interval(cluster_bootstrap(lambda i: _auc(y[i], p[i]), len(y), groups, n_boot))
    return row


def rate_with_ci(flags, groups, n_boot: int = N_BOOT) -> dict:
    f = np.asarray(flags, float)
    if len(f) == 0:
        return {"n": 0, "rate": None, "ci": None}
    return {"n": int(len(f)), "events": int(f.sum()), "rate": float(f.mean()),
            "ci": interval(cluster_bootstrap(lambda i: float(f[i].mean()), len(f), groups, n_boot))}


# --------------------------------------------------------------- discovery
def find_runs(res: Path) -> dict[str, dict[int, Path]]:
    """{architecture: {training seed: run folder}}; the primary seed is read from the record."""
    runs: dict[str, dict[int, Path]] = {}
    for d in sorted(res.iterdir()):
        m = re.match(r"^(?:fracatlas|smoke)_(.+?)(?:_seed(\d+))?$", d.name)
        if not (d.is_dir() and m):
            continue
        arch = m.group(1)
        rec = d / "metrics" / f"{arch}_training.json"
        if arch not in CNNS or not rec.exists():
            continue
        seed = int(json.loads(rec.read_text())["train_seed"])
        runs.setdefault(arch, {})[seed] = d
    return runs


def stem(path: str) -> str:
    """File name without folder and extension, for paths written on Linux or on Windows."""
    name = re.split(r"[\\/]", str(path))[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def load_internal(run: Path, arch: str) -> pd.DataFrame:
    df = pd.read_csv(run / "predictions" / f"{arch}.csv")
    df["stem"] = df.path.map(stem)
    return df.sort_values(["split", "path"]).reset_index(drop=True)


def load_external(run: Path) -> pd.DataFrame | None:
    f = run / "predictions" / "external_grazpedwri_predictions.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["stem"] = df.path.map(stem)
    df["patient"] = df.stem.str.split("_").str[0]
    return df.sort_values("stem").reset_index(drop=True)


def close(a, b, tol=1e-9) -> bool:
    return a is None or b is None or abs(float(a) - float(b)) <= tol


# --------------------------------------------------------------------- main
def analyse(res: Path, fracatlas_csv: Path | None, n_boot: int = N_BOOT) -> dict:
    runs = find_runs(res)
    if not runs:
        raise SystemExit(f"no completed training run below {res}")
    ref = "efficientnet_b0" if "efficientnet_b0" in runs else next(iter(runs))
    primary_seed = SEED if SEED in runs[ref] else min(runs[ref])
    ref_dir = runs[ref][primary_seed]
    out: dict = {"reference_model": ref, "primary_seed": primary_seed, "n_boot": n_boot,
                 "architectures": {a: sorted(s) for a, s in runs.items()}, "checks": []}

    def check(name: str, ok: bool) -> None:
        out["checks"].append({"check": name, "ok": bool(ok)})
        if not ok:
            raise SystemExit(f"CROSS-CHECK FAILED: {name}")

    # ---- per run: thresholds, internal and external metrics ---------------
    per_run: dict[str, dict[int, dict]] = {}
    ext_frames: dict[str, pd.DataFrame] = {}
    int_frames: dict[str, pd.DataFrame] = {}
    for arch, seeds in runs.items():
        per_run[arch] = {}
        for seed, d in sorted(seeds.items()):
            df = load_internal(d, arch)
            val, test = df[df.split == "val"], df[df.split == "test"]
            thr = float(select_threshold(val.y_true.values, val.y_prob.values, "youden"))
            hs = select_threshold_at_sensitivity(val.y_true.values, val.y_prob.values, 0.95)
            rec = {"threshold": thr, "triage_threshold": float(hs["threshold"]),
                   "internal": operating_metrics(test.y_true.values, test.y_prob.values, thr),
                   "internal_triage": operating_metrics(test.y_true.values, test.y_prob.values, hs["threshold"]),
                   "training": {k: json.loads((d / "metrics" / f"{arch}_training.json").read_text()).get(k)
                                for k in ("best_val_auc", "best_epoch", "epochs_run", "train_seconds")}}
            ext = load_external(d)
            if ext is not None:
                rec["external"] = operating_metrics(ext.y_true.values, ext.y_prob.values, thr)
                rec["external_triage"] = operating_metrics(ext.y_true.values, ext.y_prob.values, hs["threshold"])
                ej = json.loads((d / "metrics" / "external_grazpedwri_eval.json").read_text())
                check(f"{arch} seed {seed}: external threshold is the frozen one", close(ej["threshold"], thr))
                check(f"{arch} seed {seed}: external ROC-AUC", close(ej["test_metrics"]["roc_auc"],
                                                                      rec["external"]["roc_auc"]))
                if seed == primary_seed:
                    rec["external_ci"] = ej["bootstrap_ci"]
                    rec["external_triage_ci"] = (ej.get("high_sensitivity_operating_point") or {}).get("bootstrap_ci")
                    rec["external_n_patients"] = ej["n_patients"]
                    rec["external_excluded_unreadable"] = len(ej.get("excluded_unreadable", []))
                    ext_frames[arch] = ext
            if seed == primary_seed:
                int_frames[arch] = df
            per_run[arch][seed] = rec
    out["runs"] = per_run

    # ---- cross-check against the pipeline's own evaluation ----------------
    allm_file = ref_dir / "metrics" / "all_models.json"
    allm = json.loads(allm_file.read_text()) if allm_file.exists() else {}
    for arch in runs:
        if arch in allm and primary_seed in per_run[arch]:
            mine = per_run[arch][primary_seed]
            check(f"{arch}: threshold equals the pipeline's", close(allm[arch]["threshold"], mine["threshold"]))
            for k in ("roc_auc", "recall_sensitivity", "specificity", "accuracy", "pr_auc"):
                check(f"{arch}: internal {k} equals the pipeline's",
                      close(allm[arch]["metrics"].get(k), mine["internal"].get(k)))
    out["pipeline"] = {"all_models": allm}

    # ---- seeds --------------------------------------------------------------
    seeds_summary = {}
    for arch, recs in per_run.items():
        s = {"seeds": sorted(recs)}
        for cohort in ("internal", "external"):
            have = [r[cohort] for r in recs.values() if cohort in r]
            if have:
                s[cohort] = {k: spread(h[k] for h in have)
                             for k in ("roc_auc", "recall_sensitivity", "specificity")}
        seeds_summary[arch] = s
    out["seeds"] = seeds_summary
    common = sorted(set.intersection(*[set(r) for r in per_run.values()])) if per_run else []
    rank = {}
    for cohort in ("internal", "external"):
        wins = {}
        for arch in per_run:
            if arch == ref:
                continue
            ok = [s for s in common if cohort in per_run[arch][s] and cohort in per_run[ref][s]]
            wins[arch] = {"seeds": len(ok),
                          "reference_higher": int(sum(per_run[ref][s][cohort]["roc_auc"]
                                                      > per_run[arch][s][cohort]["roc_auc"] for s in ok))}
        rank[cohort] = wins
    out["seed_ranking_reference_vs_others"] = rank

    # ---- external paired comparisons (patient-level bootstrap) -------------
    if ref in ext_frames:
        base = ext_frames[ref]
        comp, pvals_auc, pvals_mc = {}, {}, {}
        for arch, df in ext_frames.items():
            if arch == ref:
                continue
            check(f"external cases of {arch} and {ref} are the same", (df.stem.values == base.stem.values).all())
            d = auc_difference(base.y_true.values, base.y_prob.values, df.y_prob.values,
                               base.patient.values, n_boot)
            mc = mcnemar_test(base.y_true.values,
                              (base.y_prob.values >= per_run[ref][primary_seed]["threshold"]).astype(int),
                              (df.y_prob.values >= per_run[arch][primary_seed]["threshold"]).astype(int))
            comp[arch] = {"auc": d, "mcnemar_ignoring_clustering": mc}
            pvals_auc[arch], pvals_mc[arch] = d["p_value"], mc["p_value"]
        for arch, p in holm(pvals_auc).items():
            comp[arch]["auc"]["p_holm"] = p
        for arch, p in holm(pvals_mc).items():
            comp[arch]["mcnemar_ignoring_clustering"]["p_holm"] = p
        out["external_comparisons"] = comp

    # ---- internal paired comparisons with Holm ------------------------------
    if allm.get("comparisons"):
        de = {k: v["delong"]["p_value"] for k, v in allm["comparisons"].items()}
        mc = {k: v["mcnemar"]["p_value"] for k, v in allm["comparisons"].items()}
        hd, hm = holm(de), holm(mc)
        out["internal_comparisons"] = {
            k.split("_vs_")[1]: {"delong": v["delong"], "mcnemar": v["mcnemar"],
                                 "delong_p_holm": hd[k], "mcnemar_p_holm": hm[k]}
            for k, v in allm["comparisons"].items()}

    # ---- calibration --------------------------------------------------------
    cal = {}
    for arch in runs:
        c = {}
        if arch in int_frames:
            t = int_frames[arch][int_frames[arch].split == "test"]
            c["internal"] = calibration(t.y_true.values, t.y_prob.values)
        if arch in ext_frames:
            c["external"] = calibration(ext_frames[arch].y_true.values, ext_frames[arch].y_prob.values)
        cal[arch] = c
    out["calibration"] = cal

    # ---- subgroups: internal ------------------------------------------------
    sub: dict = {"internal": {}, "external": {}}
    if fracatlas_csv and Path(fracatlas_csv).exists():
        meta = pd.read_csv(fracatlas_csv)
        meta["stem"] = meta.image_id.map(stem)
        out["fracatlas_release"] = {
            "rows": int(len(meta)), "fractured": int(meta.fractured.sum()),
            "hardware": int(meta.hardware.sum()) if "hardware" in meta else None,
            "hardware_and_fractured": int(((meta.hardware == 1) & (meta.fractured == 1)).sum())
            if "hardware" in meta else None}
        for arch, df in int_frames.items():
            t = df[df.split == "test"].merge(meta, on="stem", how="left")
            thr = per_run[arch][primary_seed]["threshold"]
            rows = [subgroup_row(t.y_true.values, t.y_prob.values, thr, None, "all", n_boot)]
            defs = []
            if "hardware" in t:
                defs += [("hardware: yes", t.hardware == 1), ("hardware: no", t.hardware == 0)]
            for region in ("hand", "leg", "hip", "shoulder"):
                if region in t:
                    defs.append((f"region: {region}", t[region] == 1))
            for label, mask in defs:
                m = mask.fillna(False).to_numpy(bool)
                rows.append(subgroup_row(t.y_true.values[m], t.y_prob.values[m], thr, None, label, n_boot))
            sub["internal"][arch] = rows

    # ---- subgroups and shortcut analysis: external ---------------------------
    ext_meta_file = res / "external_dataset.csv"
    if ext_frames and ext_meta_file.exists():
        em = read_metadata_table(ext_meta_file)
        em.columns = [c.lower() for c in em.columns]
        idcol, _ = grazpedwri_columns(em.columns)
        if idcol is None:
            raise SystemExit(f"{ext_meta_file}: no file-name column among {list(em.columns)}")
        em["stem"] = em[idcol].astype(str).str.replace(r"\.(png|jpg)$", "", regex=True)
        em["_listed"] = True

        def flag(col):
            return (pd.to_numeric(em[col], errors="coerce").fillna(0) > 0) if col in em else None

        for c in ("cast", "metal", "osteopenia", "initial_exam", "diagnosis_uncertain"):
            f = flag(c)
            if f is not None:
                em[f"_{c}"] = f
        desc = {"rows": int(len(em)), "patients": int(em.patient_id.nunique()) if "patient_id" in em else None}
        if "age" in em:
            age = pd.to_numeric(em.age, errors="coerce")
            desc["age_mean"], desc["age_sd"] = float(age.mean()), float(age.std(ddof=1))
            desc["age_median"], desc["age_min"], desc["age_max"] = (float(age.median()), float(age.min()),
                                                                     float(age.max()))
            if "patient_id" in em:
                first = em.assign(_a=age).sort_values("_a").groupby("patient_id").head(1)
                desc["patient_age_at_first_image_mean"] = float(first._a.mean())
                desc["patient_age_at_first_image_sd"] = float(first._a.std(ddof=1))
                if "gender" in em:
                    desc["patients_by_sex"] = {str(k): int(v) for k, v in
                                               first.gender.value_counts(dropna=False).items()}
        if "gender" in em:
            desc["images_by_sex"] = {str(k): int(v) for k, v in em.gender.value_counts(dropna=False).items()}
        if "projection" in em:
            desc["images_by_projection"] = {str(k): int(v) for k, v in
                                            em.projection.value_counts(dropna=False).items()}
        for c in ("cast", "metal", "osteopenia", "initial_exam", "diagnosis_uncertain"):
            if f"_{c}" in em:
                desc[f"images_with_{c}"] = int(em[f"_{c}"].sum())
        if "fracture_visible" in em:
            desc["fracture_visible"] = int((pd.to_numeric(em.fracture_visible, errors="coerce").fillna(0) > 0).sum())
        if "device_manufacturer" in em:
            desc["device_manufacturer"] = {str(k): int(v) for k, v in
                                           em.device_manufacturer.value_counts(dropna=False).items()}
        out["external_release"] = desc

        for arch, df in ext_frames.items():
            t = df.merge(em, on="stem", how="left")
            check(f"{arch}: every external prediction has a dataset.csv row", bool(t._listed.notna().all()))
            thr = per_run[arch][primary_seed]["threshold"]
            y, p, g = t.y_true.values, t.y_prob.values, t.patient.values
            rows = [subgroup_row(y, p, thr, g, "all", n_boot)]
            defs = []
            if "gender" in t:
                defs += [("sex: male", t.gender == "M"), ("sex: female", t.gender == "F")]
            if "age" in t:
                age = pd.to_numeric(t.age, errors="coerce")
                defs += [("age: under 6 years", age < 6), ("age: 6 to under 12 years", (age >= 6) & (age < 12)),
                         ("age: 12 years and over", age >= 12)]
            if "projection" in t:
                for v in sorted(pd.unique(t.projection.dropna())):
                    defs.append((f"projection: {int(v) if float(v).is_integer() else v}", t.projection == v))
            for c in ("cast", "metal", "osteopenia", "initial_exam"):
                if f"_{c}" in t:
                    defs += [(f"{c}: yes", t[f"_{c}"] == True), (f"{c}: no", t[f"_{c}"] == False)]  # noqa: E712
            for label, mask in defs:
                m = mask.fillna(False).to_numpy(bool)
                rows.append(subgroup_row(y[m], p[m], thr, g[m], label, n_boot))
            sub["external"][arch] = rows

            neg = y == 0
            pred = p >= thr
            shortcut = {}
            for c in ("cast", "metal"):
                if f"_{c}" in t:
                    has = t[f"_{c}"].to_numpy(bool)
                    shortcut[c] = {
                        "false_positive_rate_with": rate_with_ci(pred[neg & has], g[neg & has], n_boot),
                        "false_positive_rate_without": rate_with_ci(pred[neg & ~has], g[neg & ~has], n_boot),
                        "fractured_share_with": float(y[has].mean()) if has.any() else None,
                        "fractured_share_without": float(y[~has].mean()) if (~has).any() else None,
                        "images_with": int(has.sum())}
            out.setdefault("external_shortcuts", {})[arch] = shortcut
    out["subgroups"] = sub

    # ---- Grad-CAM localisation ------------------------------------------------
    loc = {}
    for f in sorted((res / "gradcam").glob("*_localisation.csv")) if (res / "gradcam").is_dir() else []:
        m = re.match(r"^(internal|external)_(.+)_localisation$", f.stem)
        if not m:
            continue
        cohort, arch = m.groups()
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        summ = json.loads(f.with_name(f.stem + "_summary.json").read_text())
        if df.empty:
            loc.setdefault(cohort, {})[arch] = {**summ, "note": "no image with a box"}
            continue
        g = df.stem.astype(str).str.split("_").str[0].values if cohort == "external" else None
        size = int(summ.get("map_size", 224))
        tol = 15.0 * size / 224.0
        within = (df.distance_px <= tol).to_numpy(float)
        detected = df.predicted_positive.to_numpy(bool)
        loc.setdefault(cohort, {})[arch] = {
            "scored": int(len(df)), "fractured_images": summ["fractured_images"],
            "without_a_box": summ["without_a_box"], "empty_maps": int(df.cam_empty.sum()),
            "hit": rate_with_ci(df.hit.values, g, n_boot),
            "hit_within_15px": rate_with_ci(within, g, n_boot),
            "hit_within_15px_detected_only": rate_with_ci(within[detected], g[detected] if g is not None else None, n_boot),
            "hit_within_15px_missed_only": rate_with_ci(within[~detected], g[~detected] if g is not None else None, n_boot),
            "mean_energy_in_box": float(df.energy_in_box.mean()),
            "mean_box_area": float(df.box_area.mean()),
            "median_distance_px": float(df.distance_px.median()), "map_size": size}
    out["gradcam_localisation"] = loc

    # ---- records copied as they are -------------------------------------------
    for name, key in (("STATUS.json", "status"), ("JOURNAL_STATUS.json", "journal_status"),
                      ("WEIGHTS.json", "weights"), ("fracatlas_copy_check.json", "fracatlas_copy_check")):
        f = res / name
        if f.exists():
            j = json.loads(f.read_text())
            if key == "status":
                j = {k: v for k, v in j.items() if k not in ("pip_freeze",)}
            out[key] = j
    f = res / "external_cache_record.json"
    if f.exists():
        out["external_cache"] = {k: v for k, v in json.loads(f.read_text()).items() if not k.startswith("_")}
    for name in ("inference_timing.json", "inference_timing_gpu.json", f"{ref}_training.json"):
        f = ref_dir / "metrics" / name
        if f.exists():
            j = json.loads(f.read_text())
            if name.endswith("_training.json"):
                j = {k: v for k, v in j.items() if k != "history"} | {"history_length": len(j.get("history", []))}
            out[name.replace(".json", "")] = j
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--fracatlas-csv", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = Path(args.results)
    summary = analyse(res, Path(args.fracatlas_csv) if args.fracatlas_csv else None, args.n_boot)
    dest = Path(args.out) if args.out else res / "journal_summary.json"
    dest.write_text(json.dumps(summary, indent=1, default=float))
    print(f"{len(summary['checks'])} cross-checks passed; written {dest}")
    for arch, s in summary["seeds"].items():
        for cohort in ("internal", "external"):
            if cohort in s:
                a = s[cohort]["roc_auc"]
                sd = f"{a['sd']:.4f}" if a["sd"] is not None else "n/a"
                print(f"  {arch:16s} {cohort:8s} ROC-AUC mean {a['mean']:.4f} sd {sd} over {a['n']} seed(s)")


if __name__ == "__main__":
    main()
