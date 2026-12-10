"""Tools added for the journal run: external cache, Grad-CAM localisation,
pretrained-weight mapping and the FracAtlas fingerprint."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.dataset import RadiographDataset, load_grazpedwri_manifest, load_radiograph
from src.preprocessing import build_transforms

ROOT = Path(__file__).resolve().parents[1]


# Worker processes of the cache are started fresh ("spawn", as on Windows) and
# import cache_external by name: the scripts folder must be importable.
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cache = _load("cache_external")
gca = _load("gradcam_analysis")
gpw = _load("get_pretrained_weights")
fpr = _load("fracatlas_fingerprint")


# ------------------------------------------------------------ external cache
def _external(tmp_path, n=12):
    """A GRAZPEDWRI-DX stand-in in the Kaggle layout: images_part*/, 16-bit, 8-bit and RGB files."""
    rng = np.random.default_rng(3)
    root = tmp_path / "graz"
    rows = []
    for i in range(n):
        part = root / f"images_part{1 + i % 2}"
        part.mkdir(parents=True, exist_ok=True)
        stem = f"{i // 2:04d}_{1000 + i}_01_WRI-L{1 + i % 2}_M010"
        h, w = int(rng.integers(150, 400)), int(rng.integers(100, 300))
        if i % 3 == 0:        # 16-bit with a narrow window, as the real release
            a = rng.integers(2000, 9000, (h, w)).astype(np.uint16)
            Image.fromarray(a).save(part / f"{stem}.png")
        elif i % 3 == 1:      # 8-bit greyscale
            Image.fromarray(rng.integers(0, 255, (h, w), dtype=np.uint8)).save(part / f"{stem}.png")
        else:                 # RGB with identical channels
            g = rng.integers(0, 255, (h, w), dtype=np.uint8)
            Image.fromarray(np.stack([g] * 3, -1)).save(part / f"{stem}.png")
        rows.append({"filestem": stem, "patient_id": i // 2, "fracture_visible": 1 if i % 3 else ""})
    pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)
    return root, rows


def _run_cache(monkeypatch, src, out, size=64, workers=1):
    monkeypatch.setattr(sys, "argv", ["x", "--src-root", str(src), "--out", str(out),
                                      "--image-size", str(size), "--workers", str(workers),
                                      "--verify", "50"])
    cache.main()
    return json.loads((out / "CACHE_RECORD.json").read_text())


def test_cached_images_give_exactly_the_tensors_of_the_originals(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    rec = _run_cache(monkeypatch, src, tmp_path / "cache")
    assert rec["cached"] == len(rows) and rec["failed"] == [] and rec["verification"]["identical"]
    assert rec["n_csv_rows_without_png"] == 0 and rec["csv_rows"] == len(rows)
    tf = build_transforms(64, False, "imagenet")
    originals = cache.find_images(src)
    m = load_grazpedwri_manifest(tmp_path / "cache")
    ds = RadiographDataset(m, tf, tmp_path / "cache")
    assert len(ds) == len(rows)
    for i in range(len(ds)):
        x, y, path = ds[i]
        stem = Path(path).stem
        assert torch.equal(x, tf(load_radiograph(originals[stem]))), stem
    # labels and patients come from the copied dataset.csv, unchanged
    assert int(m.label.sum()) == sum(1 for r in rows if r["fracture_visible"] == 1)
    assert m.patient_id.nunique() == len(rows) // 2


def test_cache_lists_an_undecodable_file_and_does_not_cache_it(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    bad = next(iter(sorted(src.rglob("*.png"))))
    bad.write_bytes(bad.read_bytes()[:200])            # truncated: opens, cannot be decoded
    rec = _run_cache(monkeypatch, src, tmp_path / "cache")
    assert rec["cached"] == len(rows) - 1
    assert [f["stem"] for f in rec["failed"]] == [bad.stem]
    assert not (tmp_path / "cache" / "images" / bad.name).exists()


def test_cache_is_resumable_and_parallel_pass_gives_the_same_files(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    _run_cache(monkeypatch, src, tmp_path / "a", workers=1)
    _run_cache(monkeypatch, src, tmp_path / "b", workers=2)
    for f in sorted((tmp_path / "a" / "images").glob("*.png")):
        assert np.array_equal(np.asarray(Image.open(f)),
                              np.asarray(Image.open(tmp_path / "b" / "images" / f.name)))
    rec = _run_cache(monkeypatch, src, tmp_path / "a", workers=1)      # second pass: nothing to do
    assert rec["cached"] == len(rows) and rec["source_modes"]


def test_identical_copies_of_a_picture_are_accepted_and_counted(tmp_path, monkeypatch):
    """Some redistributions hold every picture twice (release folders plus a
    tree prepared for a detector). That must not stop the external test."""
    src, rows = _external(tmp_path)
    twin_dir = src / "folder_structure" / "yolov5" / "images" / "train"
    twin_dir.mkdir(parents=True)
    originals = sorted(src.rglob("*.png"))
    for p in originals[:5]:
        shutil.copy(p, twin_dir / p.name)
    found, report = cache.find_images_with_report(src)
    assert len(found) == len(rows) and report["stems_with_identical_copies"] == 5
    assert report["png_files_on_disk"] == len(rows) + 5
    assert all(found[p.stem] == p for p in originals[:5])              # the release folder is the one read
    rec = _run_cache(monkeypatch, src, tmp_path / "cache")
    assert rec["cached"] == len(rows) and rec["stems_with_identical_copies"] == 5


def test_differing_copy_outside_the_release_folders_is_not_used(tmp_path):
    src, rows = _external(tmp_path)
    first = sorted(src.rglob("*.png"))[0]
    other_dir = src / "folder_structure" / "yolov5" / "images"
    other_dir.mkdir(parents=True)
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(other_dir / first.name)   # a re-encoded copy
    found, report = cache.find_images_with_report(src)
    assert found[first.stem] == first
    assert report["stems_with_differing_copies_release_folder_used"] == 1


def test_probe_caches_a_spread_sample_and_never_marks_the_cache_complete(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    out = tmp_path / "probe"
    monkeypatch.setattr(sys, "argv", ["cache_external.py", "--src-root", str(src), "--out", str(out),
                                      "--image-size", "64", "--workers", "1", "--verify", "50", "--limit", "6"])
    cache.main()
    rec = json.loads((out / "CACHE_RECORD.json").read_text())
    assert rec["cached"] == 6 and rec["limit"] == 6 and rec["png_files_found"] == len(rows)
    assert rec["verification"]["identical"] and rec["verification"]["checked"] == 6
    assert not (out / "DONE").exists()
    stems = sorted(p.stem for p in src.rglob("*.png"))
    cached = sorted(p.stem for p in (out / "images").glob("*.png"))
    assert cached[0] == stems[0] and cached[-1] == stems[-1]            # spread over the whole list


def test_a_half_written_cache_file_is_never_taken_for_a_finished_one(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    out = tmp_path / "cache"
    (out / "images").mkdir(parents=True)
    stem = sorted(p.stem for p in src.rglob("*.png"))[0]
    (out / "images" / f"{stem}.png.part").write_bytes(b"half a picture")     # a stop during the write
    rec = _run_cache(monkeypatch, src, out)
    assert rec["cached"] == len(rows) and rec["failed"] == []
    assert not list((out / "images").glob("*.part"))
    Image.open(out / "images" / f"{stem}.png").load()


def test_two_different_files_with_one_stem_are_refused(tmp_path):
    src, _ = _external(tmp_path)
    first = sorted(src.rglob("*.png"))[0]
    other = src / "images_part2" / first.name
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(other)
    with pytest.raises(RuntimeError, match="share the stem"):
        cache.find_images(src)


# ------------------------------------------------------- Grad-CAM localisation
def test_boxes_are_read_for_one_class_only_and_bad_lines_are_skipped(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("3 0.5 0.5 0.2 0.4\n4 0.1 0.1 0.1 0.1\nnot a box\n3 0.2 0.2 0 0.1\n3 0.25 0.75 0.1 0.1 9 9\n")
    assert gca.read_boxes(f, 3) == [(0.5, 0.5, 0.2, 0.4), (0.25, 0.75, 0.1, 0.1)]
    assert gca.read_boxes(tmp_path / "missing.txt", 3) == []


def test_mask_covers_the_box_and_a_tiny_box_keeps_one_pixel():
    m = gca.boxes_to_mask([(0.5, 0.5, 0.5, 0.25)], 100)
    assert m[50, 50] and m[40, 30] and not m[30, 50] and not m[50, 80]
    assert abs(m.mean() - 0.125) < 0.02
    assert gca.boxes_to_mask([(0.999, 0.999, 1e-4, 1e-4)], 50).sum() == 1


def test_localisation_scores_hit_distance_and_energy():
    mask = gca.boxes_to_mask([(0.25, 0.25, 0.2, 0.2)], 100)
    cam = np.zeros((100, 100), np.float32)
    cam[25, 25] = 1.0
    s = gca.localisation_scores(cam, mask)
    assert s["hit"] == 1 and s["distance_px"] == 0 and s["energy_in_box"] == 1.0
    cam = np.zeros((100, 100), np.float32)
    cam[25, 55] = 1.0                                    # 20 pixels right of the box edge (x = 35)
    cam[25, 25] = 0.5
    s = gca.localisation_scores(cam, mask)
    assert s["hit"] == 0 and 19.5 <= s["distance_px"] <= 21.5
    assert abs(s["energy_in_box"] - 1 / 3) < 1e-6 and (s["max_x"], s["max_y"]) == (55, 25)
    empty = gca.localisation_scores(np.zeros((10, 10), np.float32), np.ones((10, 10), bool))
    assert empty["cam_empty"] == 1 and empty["hit"] == 0


def test_case_selection_keeps_the_rule_case_and_adds_distinct_random_ones():
    rng = np.random.default_rng(0)
    y = np.array([1] * 40 + [0] * 60)
    p = np.clip(0.35 * y + rng.uniform(0, 0.7, 100), 0, 1)
    cases = gca.pick_cases(y, p, 0.5, n_random=3)
    again = gca.pick_cases(y, p, 0.5, n_random=3)
    assert cases == again                                 # fixed seed
    for kind in gca.KINDS:
        got = [c for c in cases if c["kind"] == kind]
        assert got[0]["selection"] == "rule" and len({c["index"] for c in got}) == len(got) == 4
        for c in got:
            truth, pred = y[c["index"]], int(p[c["index"]] >= 0.5)
            assert (truth, pred) == {"true_positive": (1, 1), "true_negative": (0, 0),
                                     "false_positive": (0, 1), "false_negative": (1, 0)}[kind]
    tp = [c["index"] for c in cases if c["kind"] == "true_positive"]
    assert p[tp[0]] == p[(y == 1) & (p >= 0.5)].max()


# ------------------------------------------------------------ pretrained weights
def test_timm_efficientnet_tensors_are_renamed_in_order_and_shapes_are_enforced():
    from torchvision import models
    ref = models.efficientnet_b0(weights=None).state_dict()
    keys = [k for k in ref if not k.endswith("num_batches_tracked")]
    src = {f"timm_name_{i:03d}": torch.full_like(ref[k], float(i)) for i, k in enumerate(keys)}
    out = gpw.timm_efficientnet_b0_to_torchvision(src)
    assert list(out) == keys
    assert all(float(out[k].flatten()[0]) == i for i, k in enumerate(keys))
    models.efficientnet_b0(weights=None).load_state_dict(out, strict=False)
    wrong = dict(src)
    first = next(iter(wrong))
    wrong[first] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="shape mismatch"):
        gpw.timm_efficientnet_b0_to_torchvision(wrong)
    with pytest.raises(ValueError, match="tensor count"):
        gpw.timm_efficientnet_b0_to_torchvision({k: v for k, v in list(src.items())[:-1]})


def test_state_dict_digest_depends_on_values_and_names_not_on_order():
    a = {"w": torch.arange(6.0).reshape(2, 3), "b": torch.zeros(2)}
    b = {"b": torch.zeros(2), "w": torch.arange(6.0).reshape(2, 3)}
    assert gpw.state_dict_digest(a) == gpw.state_dict_digest(b)
    c = {"w": torch.arange(6.0).reshape(2, 3) + 1e-6, "b": torch.zeros(2)}
    assert gpw.state_dict_digest(a) != gpw.state_dict_digest(c)
    assert gpw.state_dict_digest(a) != gpw.state_dict_digest({"w2": a["w"], "b": a["b"]})


# ------------------------------------------------------------------ fingerprint
def test_fingerprint_reports_a_changed_a_missing_and_an_extra_file(tmp_path):
    def make(root, change=False):
        for sub, n in (("Fractured", 3), ("Non_fractured", 4)):
            (root / "images" / sub).mkdir(parents=True)
            for i in range(n):
                (root / "images" / sub / f"IMG{i}.jpg").write_bytes(f"{sub}{i}".encode())
        (root / "dataset.csv").write_text("image_id,fractured\n")
    make(tmp_path / "a")
    make(tmp_path / "b")
    ref = fpr.fingerprint(tmp_path / "a")
    assert fpr.compare(ref, fpr.fingerprint(tmp_path / "b"))["same_copy"]
    (tmp_path / "b" / "images" / "Fractured" / "IMG0.jpg").write_bytes(b"changed")
    (tmp_path / "b" / "images" / "Fractured" / "IMG1.jpg").unlink()
    (tmp_path / "b" / "images" / "Non_fractured" / "NEW.jpg").write_bytes(b"new")
    (tmp_path / "b" / "dataset.csv").write_text("image_id,fractured\nIMG0.jpg,1\n")
    rep = fpr.compare(ref, fpr.fingerprint(tmp_path / "b"))
    assert (rep["identical"], rep["different_content"], rep["missing_here"], rep["extra_here"]) == (5, 1, 1, 1)
    assert not rep["dataset_csv_identical"] and not rep["same_copy"]


# ------------------------------------------------------------------- the driver
rj = _load("run_journal")


def test_yolo_labels_are_found_and_the_class_id_comes_from_meta_yaml(tmp_path):
    lab = tmp_path / "folder_structure" / "yolov5" / "labels"
    lab.mkdir(parents=True)
    (tmp_path / "other" / "labels").mkdir(parents=True)                # empty: must not win
    for i in range(3):
        (lab / f"a{i}.txt").write_text("3 0.5 0.5 0.1 0.1\n")
    assert rj.discover_yolo_labels(tmp_path)["class_id_source"].startswith("default class id 3")
    (lab.parent / "meta.yaml").write_text("names:\n- text\n- metal\n- fracture\n")
    found = rj.discover_yolo_labels(tmp_path)
    assert found["labels_dir"] == str(lab) and found["label_files"] == 3 and found["class_id"] == 2
    (lab.parent / "meta.yaml").write_text("names:\n  0: fracture\n  1: metal\n")
    assert rj.discover_yolo_labels(tmp_path)["class_id"] == 0
    assert rj.discover_yolo_labels(tmp_path / "other") is None


def test_derived_config_changes_only_what_was_asked(tmp_path):
    import yaml
    base = ROOT / "configs" / "fracatlas_resnet50.yaml"
    before = yaml.safe_load(base.read_text())
    dest = rj.make_config(base, tmp_path / "c.yaml", data_root=tmp_path / "d", output_dir=tmp_path / "o",
                          weights_path="/w/r50.pth", num_workers=None, epochs=None, head_only=None)
    after = yaml.safe_load(dest.read_text())
    assert after["data"]["root"] == str(tmp_path / "d") and after["output_dir"] == str(tmp_path / "o")
    assert after["model"]["weights_path"] == "/w/r50.pth"
    for section in ("train", "eval"):
        assert after[section] == before[section]                        # the protocol is untouched
    assert after["seed"] == before["seed"] == 42
    assert {k: v for k, v in after["model"].items() if k != "weights_path"} == before["model"]
    from src.config import load_config
    assert load_config(dest).model.weights_path == "/w/r50.pth"


def test_a_failed_stage_is_recorded_and_dependent_stages_are_skipped(tmp_path):
    J = rj.Journal(tmp_path, budget_h=1.0)
    made = tmp_path / "made.txt"
    assert J.stage("make", made, [sys.executable, "-c", f"open(r'{made}','w').write('x')"])
    assert J.stage("make", made, [sys.executable, "-c", "raise SystemExit(9)"])        # not rerun
    assert not J.stage("fail", tmp_path / "never.txt", [sys.executable, "-c", "raise SystemExit(3)"])
    assert not J.stage("ok but no output", tmp_path / "never.txt", [sys.executable, "-c", "pass"])
    assert not J.stage("dependent", tmp_path / "x.txt", [sys.executable, "-c", "pass"],
                       needs=(tmp_path / "never.txt",))
    J.budget_h = -1.0
    assert not J.stage("late", tmp_path / "y.txt", [sys.executable, "-c", "pass"], over_budget_ok=False)
    states = {s["stage"]: s for s in json.loads(J.status_file.read_text())["stages"]}
    assert states["make"]["state"] == "already done"
    assert states["fail"]["state"] == "failed" and states["fail"]["returncode"] == 3
    assert states["ok but no output"]["state"] == "failed"
    assert states["dependent"]["state"] == "skipped" and "never.txt" in states["dependent"]["reason"]
    assert states["late"] == {"stage": "late", "state": "skipped", "reason": "time budget"}


def test_cpu_description_is_a_non_empty_name_on_any_platform(monkeypatch):
    from src import utils
    assert isinstance(utils.describe_cpu(), str) and utils.describe_cpu()
    real = utils.Path.read_text

    def no_proc(self, *a, **k):
        if str(self).startswith("/proc"):
            raise FileNotFoundError(str(self))
        return real(self, *a, **k)
    monkeypatch.setattr(utils.Path, "read_text", no_proc)      # as on Windows or macOS
    assert isinstance(utils.describe_cpu(), str) and utils.describe_cpu()


# ------------------------------------- weights download on a slow or unstable line
class _RangeServer:
    """Serves one byte string. The first ``cuts`` answers stop half way."""

    def __init__(self, body: bytes, cuts: int = 0, honour_range: bool = True):
        import http.server
        import socketserver
        import threading
        outer = self
        self.body, self.cuts, self.requests = body, cuts, []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append(rng)
                start = int(rng.split("=")[1].rstrip("-")) if (rng and honour_range) else 0
                if start >= len(outer.body) and rng and honour_range:
                    self.send_response(416); self.end_headers(); return
                part = outer.body[start:]
                self.send_response(206 if (rng and honour_range) else 200)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                if outer.cuts > 0:
                    outer.cuts -= 1
                    self.wfile.write(part[: len(part) // 2])       # the line drops
                    self.wfile.flush()
                    self.connection.close()
                    return
                self.wfile.write(part)

        self.srv = socketserver.TCPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/w.pth"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


def test_interrupted_weights_download_continues_from_the_bytes_on_disk(tmp_path):
    body = bytes(range(256)) * 4000                                   # 1 MB
    srv = _RangeServer(body, cuts=2)
    try:
        dest = tmp_path / "w.pth"
        for _ in range(2):
            with pytest.raises(Exception):
                gpw.download(srv.url, dest)
            assert not dest.exists() and (tmp_path / "w.pth.part").exists()
        gpw.download(srv.url, dest)
        assert dest.read_bytes() == body and not (tmp_path / "w.pth.part").exists()
        assert srv.requests[0] is None                                # first call: whole file
        assert srv.requests[1] == f"bytes={len(body) // 2}-"          # then only what is missing
        assert srv.requests[2] == f"bytes={len(body) // 2 + len(body) // 4}-"
    finally:
        srv.close()


def test_download_starts_again_when_the_server_ignores_the_range(tmp_path):
    body = b"0123456789" * 1000
    srv = _RangeServer(body, cuts=0, honour_range=False)
    try:
        (tmp_path / "w.pth.part").write_bytes(b"x" * 3000)            # leftover of an earlier attempt
        gpw.download(srv.url, tmp_path / "w.pth")
        assert (tmp_path / "w.pth").read_bytes() == body              # not appended to the leftover
    finally:
        srv.close()


def test_download_recovers_from_a_part_file_that_does_not_fit(tmp_path):
    body = b"abc" * 500
    srv = _RangeServer(body)
    try:
        (tmp_path / "w.pth.part").write_bytes(b"x" * 5000)            # longer than the file: 416
        gpw.download(srv.url, tmp_path / "w.pth")
        assert (tmp_path / "w.pth").read_bytes() == body
    finally:
        srv.close()


# ---- 29 Nov 2026: the author's copy of GRAZPEDWRI-DX was not recognised on Windows.
# Its dataset.csv was read with a plain reader that expects a comma-separated
# UTF-8 file without a byte-order mark. A table that passed through a
# spreadsheet program can differ in each of these points.
from src import dataset as ds  # noqa: E402

_TABLE = "filestem,patient_id,age,fracture_visible\nA_1,1,10.5,1\nB_2,2,7.25,\nC_3,3,12.0,1\n"


def _variants(tmp_path):
    out = {}
    out["plain"] = tmp_path / "plain.csv"; out["plain"].write_text(_TABLE, encoding="utf-8")
    out["byte-order mark"] = tmp_path / "bom.csv"; out["byte-order mark"].write_bytes(b"\xef\xbb\xbf" + _TABLE.encode())
    out["semicolon"] = tmp_path / "semi.csv"; out["semicolon"].write_text(_TABLE.replace(",", ";"), encoding="utf-8")
    out["mark and semicolon"] = tmp_path / "bs.csv"
    out["mark and semicolon"].write_bytes(b"\xef\xbb\xbf" + _TABLE.replace(",", ";").encode())
    out["blanks"] = tmp_path / "sp.csv"; out["blanks"].write_text(_TABLE.replace(",", ", "), encoding="utf-8")
    out["tab"] = tmp_path / "tab.csv"; out["tab"].write_text(_TABLE.replace(",", "\t"), encoding="utf-8")
    out["utf-16"] = tmp_path / "u16.csv"; out["utf-16"].write_text(_TABLE, encoding="utf-16")
    out["quoted header"] = tmp_path / "q.csv"
    out["quoted header"].write_text(_TABLE.replace("filestem,patient_id,age,fracture_visible",
                                                   '"filestem","patient_id","age","fracture_visible"'), encoding="utf-8")
    out["windows line ends"] = tmp_path / "crlf.csv"
    out["windows line ends"].write_bytes(_TABLE.replace("\n", "\r\n").encode())
    return out


def test_metadata_table_is_read_whatever_program_wrote_it(tmp_path):
    ref = None
    for name, path in _variants(tmp_path).items():
        t = ds.read_metadata_table(path)
        assert list(t.columns) == ["filestem", "patient_id", "age", "fracture_visible"], name
        assert ds.grazpedwri_columns(t.columns) == ("filestem", "fracture_visible"), name
        values = (t.filestem.tolist(), t.patient_id.tolist(), t.age.tolist(), t.fracture_visible.fillna(-1).tolist())
        ref = ref or values
        assert values == ref == (["A_1", "B_2", "C_3"], [1, 2, 3], [10.5, 7.25, 12.0], [1.0, -1.0, 1.0]), name


def test_sniffing_says_how_the_table_is_written(tmp_path):
    v = _variants(tmp_path)
    assert ds.sniff_table(v["plain"])["encoding"] == "utf-8" and ds.sniff_table(v["plain"])["delimiter"] == ","
    how = ds.sniff_table(v["mark and semicolon"])
    assert how["encoding"] == "utf-8-sig" and how["delimiter"] == ";"
    assert how["first_line"].startswith("filestem;") and "\\xef\\xbb\\xbf" in how["first_bytes"]
    assert ds.sniff_table(v["utf-16"])["encoding"] == "utf-16"
    latin = tmp_path / "latin.csv"
    latin.write_bytes("filestem,hersteller\nA_1,Gerät\n".encode("cp1252"))
    assert ds.sniff_table(latin)["encoding"] == "cp1252"
    assert ds.read_metadata_table(latin).hersteller.tolist() == ["Gerät"]


def test_column_rule_ignores_letter_case_and_reports_a_missing_column():
    assert ds.grazpedwri_columns(["FileStem", "Fracture_Visible"]) == ("FileStem", "Fracture_Visible")
    assert ds.grazpedwri_columns(["image_id", "fracture visible"]) == ("image_id", "fracture visible")
    assert ds.grazpedwri_columns(["filestem", "fracture"]) == ("filestem", None)
    assert ds.grazpedwri_columns(["name", "fracture_visible"]) == (None, "fracture_visible")


def test_external_manifest_is_the_same_from_a_spreadsheet_export(tmp_path, capsys):
    src, rows = _external(tmp_path)
    for p in sorted(src.rglob("*.png")):                               # flat layout, as the cache has it
        (src / "images").mkdir(exist_ok=True)
        shutil.move(str(p), src / "images" / p.name)
    plain = ds.load_grazpedwri_manifest(src)
    text = (src / "dataset.csv").read_text()
    (src / "dataset.csv").write_bytes(b"\xef\xbb\xbf" + text.replace(",", ";").encode())
    exported = ds.load_grazpedwri_manifest(src)
    assert "labels derived from: dataset.csv column 'fracture_visible'" in capsys.readouterr().out
    assert exported.equals(plain) and int(plain.label.sum()) == sum(1 for r in rows if r["fracture_visible"] == 1)


def test_cache_record_says_how_the_table_was_written(tmp_path, monkeypatch):
    src, rows = _external(tmp_path)
    text = (src / "dataset.csv").read_text()
    (src / "dataset.csv").write_bytes(b"\xef\xbb\xbf" + text.encode())
    rec = _run_cache(monkeypatch, src, tmp_path / "cache")
    assert rec["csv_encoding"] == "utf-8-sig" and rec["csv_delimiter"] == ","
    assert rec["csv_id_column"] == "filestem" and rec["csv_fracture_column"] == "fracture_visible"
    assert rec["n_png_not_in_csv"] == 0 and rec["n_csv_rows_without_png"] == 0
    assert (tmp_path / "cache" / "dataset.csv").read_bytes() == (src / "dataset.csv").read_bytes()   # copied as is


def test_yolo_labels_split_into_sub_folders_are_counted_and_read(tmp_path):
    lab = tmp_path / "folder_structure" / "yolov5" / "labels"
    for part, names in (("train", ("a", "b", "c")), ("valid", ("d",))):
        (lab / part).mkdir(parents=True)
        for n in names:
            (lab / part / f"{n}.txt").write_text("3 0.5 0.5 0.2 0.2\n")
    (lab.parent / "meta.yaml").write_text("names:\n- text\n- metal\n")          # no class called fracture
    found = rj.discover_yolo_labels(tmp_path)
    assert found["labels_dir"] == str(lab) and found["label_files"] == 4
    assert found["class_id"] == 3 and "names no class 'fracture'" in found["class_id_source"]


def test_further_seeds_run_one_network_after_the_other():
    plan = rj.seed_plan(["efficientnet_b0", "resnet50", "vgg16"], [43, 44, 45, 46])
    assert plan[:4] == [("efficientnet_b0", s) for s in (43, 44, 45, 46)]       # the primary network first
    assert plan[4:8] == [("resnet50", s) for s in (43, 44, 45, 46)]
    assert plan[8:] == [("vgg16", s) for s in (43, 44, 45, 46)]                 # the costliest last
    assert rj.seed_plan(["a"], []) == [] and rj.seed_plan([], [43]) == []


def test_a_long_utf8_table_is_not_taken_for_another_encoding(tmp_path):
    """The encoding is judged on the first 64 kB; a two-byte character cut by
    that limit must not turn a UTF-8 file into a Windows-1252 one."""
    long = tmp_path / "long.csv"
    body = "filestem,device\n" + "".join(f"S_{i},Gerät\n" for i in range(9000))
    raw = body.encode("utf-8")
    cut = 65536
    while raw[cut - 1] != 0xC3:                                        # put the first byte of an "ä" at the limit
        raw = b"filestem,device\n" + b"x" + raw[len(b"filestem,device\n"):]
    long.write_bytes(raw)
    assert long.read_bytes()[65535] == 0xC3
    assert ds.sniff_table(long)["encoding"] == "utf-8"
    assert ds.read_metadata_table(long).device.iloc[-1] == "Gerät"
