"""The package that runs the study on a personal computer (Windows start
files, local runner). Written 19 Nov 2026: the author has no GPU and runs the
study on a 4-core laptop over several days, so stops and restarts are normal
events and the files sent back must be small enough to attach to a message."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LOCAL = next(d for d in (REPO / "local_run", REPO.parent) if (d / "run_local.py").exists())


@pytest.fixture
def rl(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_local_under_test", LOCAL / "run_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, sub in (("BASE", ""), ("DATA", "data"), ("WORK", "results"), ("CHECK", "check"),
                      ("WEIGHTS", "weights"), ("CACHE", "external_cache")):
        monkeypatch.setattr(mod, name, tmp_path / sub if sub else tmp_path)
    (tmp_path / "data").mkdir()
    return mod


def _zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, body in members.items():
            z.writestr(name, body)


def test_zip_files_in_the_data_folder_are_unpacked_once(rl, tmp_path):
    _zip(tmp_path / "data" / "FracAtlas.zip", {"FracAtlas/dataset.csv": b"image_id,fractured\n",
                                               "FracAtlas/images/Fractured/a.jpg": b"1",
                                               "FracAtlas/images/Non_fractured/b.jpg": b"2"})
    rl.unpack_zips()
    target = tmp_path / "data" / "FracAtlas_unpacked"
    assert (target / "FracAtlas" / "images" / "Fractured" / "a.jpg").read_bytes() == b"1"
    assert (target / "UNPACKED_OK.txt").exists()
    (target / "FracAtlas" / "images" / "Fractured" / "a.jpg").write_bytes(b"changed")
    rl.unpack_zips()                                                   # second start: nothing is unpacked again
    assert (target / "FracAtlas" / "images" / "Fractured" / "a.jpg").read_bytes() == b"changed"


def test_a_zip_that_writes_outside_its_folder_is_refused(rl, tmp_path):
    _zip(tmp_path / "data" / "bad.zip", {"../../escaped.txt": b"x"})
    with pytest.raises(rl.Stop, match="unsafe path"):
        rl.unpack_zips()
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_unpacking_stops_before_the_disk_is_full(rl, tmp_path, monkeypatch):
    _zip(tmp_path / "data" / "big.zip", {"a.bin": b"0" * 1000})
    monkeypatch.setattr(rl, "free_gb", lambda p: 3.0)
    with pytest.raises(rl.Stop, match="Not enough free disk space"):
        rl.unpack_zips()
    assert not (tmp_path / "data" / "big_unpacked" / "a.bin").exists()


def test_an_incomplete_download_is_named_as_such(rl, tmp_path):
    (tmp_path / "data" / "grazpedwri-dx.zip").write_bytes(b"PK\x03\x04 not a whole zip")
    with pytest.raises(rl.Stop, match="not a complete zip"):
        rl.unpack_zips()


def test_data_sets_are_found_wherever_they_were_unpacked(rl, tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "MIN_F", 1); monkeypatch.setattr(rl, "MIN_NF", 1); monkeypatch.setattr(rl, "MIN_EXT", 2)
    f = tmp_path / "data" / "my download" / "FracAtlas"
    for sub in ("Fractured", "Non_fractured"):
        (f / "images" / sub).mkdir(parents=True)
        (f / "images" / sub / "x.jpg").write_bytes(b"1")
    (f / "dataset.csv").write_text("image_id,fractured\n")
    g = tmp_path / "data" / "archive_unpacked"
    (g / "images_part1").mkdir(parents=True)
    for k in range(3):
        (g / "images_part1" / f"000{k}_1_01_WRI-L1_M010.png").write_bytes(b"1")
    (g / "dataset.csv").write_text("filestem,patient_id,fracture_visible\n")
    assert rl.locate_data() == (f, g)


def _two_datasets(tmp_path, header: bytes, n_png: int = 3):
    f = tmp_path / "data" / "FracAtlas_unpacked" / "FracAtlas"
    for sub in ("Fractured", "Non_fractured"):
        (f / "images" / sub).mkdir(parents=True)
        (f / "images" / sub / "x.jpg").write_bytes(b"1")
    (f / "dataset.csv").write_text("image_id,fractured\n")
    g = tmp_path / "data" / "archive_unpacked"
    (g / "images_part1").mkdir(parents=True)
    for k in range(n_png):
        (g / "images_part1" / f"000{k}_1_01_WRI-L1_M010.png").write_bytes(b"1")
    (g / "dataset.csv").write_bytes(header)
    return f, g


@pytest.mark.parametrize("header", [
    b"\xef\xbb\xbffilestem,patient_id,fracture_visible\r\n",          # byte-order mark (spreadsheet export)
    b"filestem;patient_id;fracture_visible\n",                         # semicolon (German or French locale)
    b"\xef\xbb\xbffilestem;patient_id;fracture_visible\n",
    b"filestem, patient_id, fracture_visible\n",                       # blanks after the commas
    b'"filestem","patient_id","fracture_visible"\n',
    b"Filestem,Patient_ID,Fracture_Visible\n",
])
def test_external_data_set_is_recognised_whatever_program_wrote_its_table(rl, tmp_path, monkeypatch, header, capsys):
    """29 Nov 2026: on the author's laptop the unpacked Kaggle download (dataset.csv,
    images_part1..4, folder_structure) was reported as "not found", because the
    table was read with a plain comma-separated UTF-8 reader."""
    monkeypatch.setattr(rl, "MIN_F", 1); monkeypatch.setattr(rl, "MIN_NF", 1); monkeypatch.setattr(rl, "MIN_EXT", 2)
    f, g = _two_datasets(tmp_path, header)
    assert rl.locate_data() == (f, g)
    out = capsys.readouterr().out
    assert "dataset.csv with 3 PNG files" in out and "fracture column: " in out


def test_unrecognised_table_is_shown_not_just_refused(rl, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rl, "MIN_F", 1); monkeypatch.setattr(rl, "MIN_NF", 1); monkeypatch.setattr(rl, "MIN_EXT", 2)
    _two_datasets(tmp_path, b"name,patient,broken\n")
    with pytest.raises(rl.Stop, match="GRAZPEDWRI-DX was not recognised"):
        rl.locate_data()
    out = capsys.readouterr().out
    assert "columns: ['name', 'patient', 'broken']" in out and "first bytes: b'name,patient,broken" in out
    assert "columns not recognised" in out


def test_incomplete_copy_is_named_as_incomplete(rl, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rl, "MIN_F", 1); monkeypatch.setattr(rl, "MIN_NF", 1); monkeypatch.setattr(rl, "MIN_EXT", 20000)
    _two_datasets(tmp_path, b"filestem,fracture_visible\n", n_png=5)
    with pytest.raises(rl.Stop):
        rl.locate_data()
    assert "only 5 PNG files, 20,000 or more are needed" in capsys.readouterr().out


def test_data_folder_description_lists_folders_and_first_bytes_of_tables(rl, tmp_path):
    _two_datasets(tmp_path, b"\xef\xbb\xbffilestem,fracture_visible\n")
    out = tmp_path / "data_layout.txt"
    rl.describe_data_folder(out)
    text = out.read_text()
    assert "archive_unpacked/images_part1  |  3 files {'.png': 3}" in text
    assert "dataset.csv: first bytes b'\\xef\\xbb\\xbffilestem,fracture_visible" in text
    assert "FracAtlas_unpacked/FracAtlas/images/Fractured  |  1 files {'.jpg': 1}" in text


def test_missing_data_stops_with_an_instruction(rl):
    with pytest.raises(rl.Stop, match="FracAtlas was not found"):
        rl.locate_data()


def test_incomplete_external_copy_is_not_accepted(rl, tmp_path, monkeypatch):
    """A half-unpacked GRAZPEDWRI-DX must not start a run of several days."""
    monkeypatch.setattr(rl, "MIN_F", 1); monkeypatch.setattr(rl, "MIN_NF", 1)
    monkeypatch.setattr(rl, "MIN_EXT", 20000)
    f = tmp_path / "data" / "FracAtlas"
    for sub in ("Fractured", "Non_fractured"):
        (f / "images" / sub).mkdir(parents=True)
        (f / "images" / sub / "x.jpg").write_bytes(b"1")
    (f / "dataset.csv").write_text("image_id,fractured\n")
    g = tmp_path / "data" / "graz"
    (g / "images_part1").mkdir(parents=True)
    (g / "images_part1" / "0001_1_01_WRI-L1_M010.png").write_bytes(b"1")
    (g / "dataset.csv").write_text("filestem,fracture_visible\n")
    with pytest.raises(rl.Stop, match="GRAZPEDWRI-DX was not recognised"):
        rl.locate_data()


def test_results_are_packed_in_parts_small_enough_to_attach(rl, tmp_path, monkeypatch):
    import os
    work = tmp_path / "results"
    (work / "fracatlas_efficientnet_b0" / "metrics").mkdir(parents=True)
    (work / "fracatlas_efficientnet_b0" / "predictions").mkdir()
    (work / "gradcam").mkdir()
    (work / "JOURNAL_STATUS.json").write_text("{}")
    (work / "fracatlas_efficientnet_b0" / "metrics" / "efficientnet_b0_eval.json").write_text('{"a": 1}')
    for k in range(6):                                                 # incompressible, 300 kB each
        (work / "gradcam" / f"case{k}.npy").write_bytes(os.urandom(300_000))
    (work / "fracatlas_efficientnet_b0" / "efficientnet_b0_best.pt").write_bytes(os.urandom(50_000))
    (work / "fracatlas_efficientnet_b0" / "efficientnet_b0_last.pt").write_bytes(b"not sent")
    monkeypatch.setattr(rl, "PART_BYTES", 700_000)
    extra = tmp_path / "CHECK_REPORT.txt"; extra.write_text("ok")
    bundles = rl.pack(work, "results_for_claude", extra=[extra, tmp_path / "missing.txt"])
    parts = [b for b in bundles if "_part" in b.name]
    assert len(parts) >= 2 and all(b.stat().st_size < 700_000 + 320_000 for b in parts)
    names: list[str] = []
    for b in bundles:
        with zipfile.ZipFile(b) as z:
            assert z.testzip() is None
            names += z.namelist()
    assert len(names) == len(set(names))                               # no file twice
    assert "results/JOURNAL_STATUS.json" in names and "results/local/CHECK_REPORT.txt" in names
    assert sum(n.startswith("results/gradcam/") for n in names) == 6
    assert "results/fracatlas_efficientnet_b0/efficientnet_b0_best.pt" in names
    assert not any(n.endswith("_last.pt") for n in names)
    assert bundles[-1].name.endswith("_model.zip")
    # A later stop packs again: the earlier set is replaced, so there is one set to send.
    stale = tmp_path / "results_for_claude_20200101_0000_part7.zip"
    stale.write_bytes(b"old")
    other = tmp_path / "check_for_claude_20200101_0000_part1.zip"
    other.write_bytes(b"other kind")
    again = rl.pack(work, "results_for_claude")
    assert not stale.exists() and other.exists()
    assert sorted(p.name for p in tmp_path.glob("results_for_claude_*.zip")) == sorted(b.name for b in again)


def test_real_thresholds_are_those_of_the_two_releases(monkeypatch):
    """Without the developer switch the runner asks for complete data sets:
    FracAtlas has 717 + 3,366 pictures, GRAZPEDWRI-DX 20,327."""
    monkeypatch.delenv("FRACTURE_CDSS_SELFTEST_EPOCHS", raising=False)
    spec = importlib.util.spec_from_file_location("run_local_plain", LOCAL / "run_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (mod.MIN_F, mod.MIN_NF, mod.MIN_EXT) == (700, 3000, 20000)
    assert mod.SEEDS == ["43", "44", "45", "46"] and mod.ARCHS == ("efficientnet_b0", "resnet50", "vgg16")


def test_log_lines_from_before_this_start_are_not_shown_again(rl, tmp_path, capsys):
    logs = tmp_path / "results" / "fracatlas_vgg16" / "logs"
    logs.mkdir(parents=True)
    old = "2026-11-19 10:00:00 | INFO | train.vgg16 | epoch   0 | train_loss=1.0 | val_auc=0.7000\n"
    (logs / "vgg16.log").write_text(old)
    code = ("import time, pathlib; time.sleep(1); "
            f"f = pathlib.Path(r'{logs / 'vgg16.log'}'); "
            "f.write_text(f.read_text() + '2026-11-19 10:20:00 | INFO | train.vgg16 | epoch   1 | val_auc=0.8000\\n'); "
            "print('child line'); time.sleep(4)")
    import os
    os.environ["FRACTURE_CDSS_SELFTEST_EPOCHS"] = "1"
    try:
        spec = importlib.util.spec_from_file_location("run_local_fast", LOCAL / "run_local.py")
        fast = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fast)                                  # polls every 2 s instead of 20 s
    finally:
        del os.environ["FRACTURE_CDSS_SELFTEST_EPOCHS"]
    fast.REPO = tmp_path
    assert fast.stream([sys.executable, "-c", code], tmp_path / "results") == 0
    out = capsys.readouterr().out
    assert "child line" in out and "val_auc=0.8000" in out and "val_auc=0.7000" not in out
    assert fast.stream([sys.executable, "-c", "raise SystemExit(3)"]) == 3      # the exit status is passed on


def test_duration_estimate_reproduces_the_measured_cpu_run(rl):
    """The estimate must give back the run it was calibrated on: 2.40 s per
    step and 26 epochs took 6,307 s; 5.07 s per step and 24 epochs 12,321 s."""
    def seconds(s, epochs):
        return s * (rl.HEAD_EPOCHS * rl.HEAD_EPOCH_STEPS + (epochs - rl.HEAD_EPOCHS) * rl.FULL_EPOCH_STEPS)
    assert seconds(2.40, 26) == pytest.approx(6307, rel=0.08)
    assert seconds(5.07, 24) == pytest.approx(12321, rel=0.08)


def test_start_files_are_plain_windows_batch_files():
    for name in ("1_CHECK.bat", "2_RUN.bat", "_setup.bat"):
        raw = (LOCAL / name).read_bytes()
        assert all(b < 128 for b in raw), name                         # cmd.exe reads them in the OEM code page
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), name
    check, run = (LOCAL / "1_CHECK.bat").read_text(), (LOCAL / "2_RUN.bat").read_text()
    assert 'cd /d "%~dp0"' in check and 'cd /d "%~dp0"' in run         # works from any folder, any drive
    assert "run_local.py check" in check and "run_local.py run" in run
    assert "PYTHONUTF8=1" in check and "PYTHONUTF8=1" in run
    assert "pause" in check and "pause" in run                         # the window stays open at the end
    setup = (LOCAL / "_setup.bat").read_text()
    assert "python-3.13.15-amd64.exe" in setup and "setup_env.py" in setup
    for f in ("setup_env.py", "run_local.py", "requirements-lock.txt"):
        assert (LOCAL / f).exists(), f


def test_every_required_package_has_a_pinned_version():
    def names(path):
        out = {}
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                for sep in ("==", ">=", "<=", "~="):
                    if sep in line:
                        out[line.split(sep)[0].strip().lower()] = (sep, line.split(sep)[1].strip())
                        break
        return out
    need, lock = names(REPO / "requirements.txt"), names(LOCAL / "requirements-lock.txt")
    assert set(need) == set(lock)
    assert all(sep == "==" for sep, _ in lock.values())

    def key(v):
        return tuple(int(x) for x in v.split(".")[:3])
    for pkg, (_, minimum) in need.items():
        assert key(lock[pkg][1]) >= key(minimum), pkg


def test_local_runner_prints_help_and_stops_when_the_code_is_missing(tmp_path):
    r = subprocess.run([sys.executable, str(LOCAL / "run_local.py")], capture_output=True, text=True)
    assert r.returncode == 0 and "run_local.py check" in r.stdout
    lonely = tmp_path / "pkg"; (lonely / "x").mkdir(parents=True)
    (lonely / "x" / "run_local.py").write_text((LOCAL / "run_local.py").read_text())
    r = subprocess.run([sys.executable, str(lonely / "x" / "run_local.py"), "run"], capture_output=True, text=True)
    assert r.returncode == 1 and "Unpack the whole package again" in r.stdout


def test_data_probe_reads_a_kaggle_style_copy_and_reports_differences(tmp_path):
    syn = tmp_path / "syn"
    subprocess.run([sys.executable, "scripts/make_synthetic_data.py", "--out", str(syn), "--kaggle-layout"],
                   cwd=REPO, check=True, capture_output=True)
    out = tmp_path / "probe.json"
    r = subprocess.run([sys.executable, "scripts/probe_datasets.py", "--frac-root", str(syn / "FracAtlas"),
                        "--ext-root", str(syn / "GRAZPEDWRI-DX"), "--scratch", str(tmp_path / "scratch"),
                        "--out", str(out), "--sample", "12"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads(out.read_text())
    g = d["grazpedwri"]
    assert d["can_run"] and d["problems"] == []
    assert g["csv_id_column"] == "filestem" and g["csv_fracture_column"] == "fracture_visible"
    assert g["images_with_label"] == g["png_stems"] > 0 and g["csv_rows_without_png"] == 0
    assert g["yolo"]["class_id"] == 3 and g["yolo"]["of_these_with_a_fracture_box"] == g["yolo"]["fractured_images_checked"]
    assert g["sample"]["cached"] == 12 and g["sample"]["verification"]["identical"]
    assert g["sample_manifest"]["images"] == 12
    assert not (tmp_path / "scratch" / "external_sample_cache").exists()        # the sample is not kept
    assert d["fracatlas"]["copy_check"]["same_copy"] is False                    # synthetic, not the audited copy
    assert any("published 20,327" in n for n in d["notes"])                      # differences are said, not hidden
    # What is needed to judge a copy without having it:
    assert g["csv_written_as"]["encoding"] == "utf-8" and g["csv_written_as"]["delimiter"] == ","
    assert g["csv_coding"]["gender"].keys() <= {"M", "F"} and g["csv_coding"]["age"]["not_a_number"] == 0
    assert len(g["csv_first_rows"]) == 3 and "filestem" in g["csv_first_rows"][0]
    folders = {row["folder"]: row for row in g["layout"]}
    assert folders["folder_structure/yolov5/labels"]["by_extension"] == {".txt": g["png_stems"]}
    assert folders["images_part1"]["by_extension"].keys() == {".png"}
    assert "names:" in g["small_files"]["folder_structure/yolov5/meta.yaml"]
    assert g["yolo"]["non_fractured_with_a_fracture_box"] == 0
    assert "3" in g["yolo"]["class_ids_seen_in_sample"]


def test_data_probe_reads_a_spreadsheet_export_with_labels_in_sub_folders(tmp_path):
    """The same copy after a spreadsheet program rewrote the table (byte-order
    mark, semicolons) and with the box files split into train and valid."""
    import shutil
    syn = tmp_path / "syn"
    subprocess.run([sys.executable, "scripts/make_synthetic_data.py", "--out", str(syn), "--kaggle-layout"],
                   cwd=REPO, check=True, capture_output=True)
    g = syn / "GRAZPEDWRI-DX"
    text = (g / "dataset.csv").read_text()
    assert ";" not in text
    (g / "dataset.csv").write_bytes(b"\xef\xbb\xbf" + text.replace(",", ";").encode())
    lab = g / "folder_structure" / "yolov5" / "labels"
    files = sorted(lab.glob("*.txt"))
    for k, f in enumerate(files):
        part = lab / ("train" if k % 3 else "valid")
        part.mkdir(exist_ok=True)
        shutil.move(str(f), part / f.name)
    out = tmp_path / "probe.json"
    r = subprocess.run([sys.executable, "scripts/probe_datasets.py", "--frac-root", str(syn / "FracAtlas"),
                        "--ext-root", str(g), "--scratch", str(tmp_path / "scratch"),
                        "--out", str(out), "--sample", "10"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads(out.read_text())["grazpedwri"]
    assert d["csv_written_as"]["encoding"] == "utf-8-sig" and d["csv_written_as"]["delimiter"] == ";"
    assert d["csv_id_column"] == "filestem" and d["csv_fracture_column"] == "fracture_visible"
    assert d["images_with_label"] == d["png_stems"] and d["fractured"] > 0
    assert d["yolo"]["label_files"] == len(files) and d["yolo"]["label_files_matching_a_png"] == len(files)
    assert d["yolo"]["of_these_with_a_fracture_box"] == d["yolo"]["fractured_images_checked"] > 0
    assert d["sample_manifest"]["images"] == 10 and d["sample"]["verification"]["identical"]


def test_data_probe_refuses_an_external_copy_without_labels(tmp_path):
    syn = tmp_path / "syn"
    subprocess.run([sys.executable, "scripts/make_synthetic_data.py", "--out", str(syn), "--kaggle-layout"],
                   cwd=REPO, check=True, capture_output=True)
    csv = syn / "GRAZPEDWRI-DX" / "dataset.csv"
    csv.write_text(csv.read_text().replace("fracture_visible", "something_else"))
    out = tmp_path / "probe.json"
    r = subprocess.run([sys.executable, "scripts/probe_datasets.py", "--frac-root", str(syn / "FracAtlas"),
                        "--ext-root", str(syn / "GRAZPEDWRI-DX"), "--scratch", str(tmp_path / "scratch"),
                        "--out", str(out)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 1
    d = json.loads(out.read_text())
    assert any("no fracture_visible column" in p and "something_else" in p for p in d["problems"])
    assert d["grazpedwri"]["layout"] and "something_else" in d["grazpedwri"]["csv_written_as"]["first_line"]
