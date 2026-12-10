"""
Download and lay out the two public datasets, with checksums.

    python scripts/download_data.py --dataset fracatlas  --out data
    python scripts/download_data.py --dataset grazpedwri --out data
    python scripts/download_data.py --dataset both       --out data

What it does
------------
1. Asks the figshare API which files belong to the article, so no file id is
   hard-coded (ids change when a dataset is re-versioned).
2. Downloads each file with resume, and compares its MD5 with the one figshare
   publishes. A mismatch aborts: a silently corrupted archive would otherwise
   surface hours later as an unreadable image.
3. Extracts and arranges the layout the loaders expect:
       <out>/FracAtlas/images/{Fractured,Non_fractured}/*.jpg, dataset.csv
       <out>/GRAZPEDWRI-DX/images/*.png, dataset.csv
4. Writes <out>/<name>/DOWNLOAD_RECORD.json (files, sizes, MD5, date, counts).

Both datasets are CC BY 4.0 and need no login.
FracAtlas      doi:10.6084/m9.figshare.22363012   (about 0.3 GB)
GRAZPEDWRI-DX  doi:10.6084/m9.figshare.14825193   (about 15 GB, 16-bit PNG)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

API = "https://api.figshare.com/v2"
ARTICLES = {"fracatlas": 22363012, "grazpedwri": 14825193}
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) fracture-cdss-downloader/1.0"}
# Used only if the API cannot be reached; the API listing is authoritative.
FALLBACK_FILES = {
    "fracatlas": [{"name": "FracAtlas.zip",
                   "download_url": "https://figshare.com/ndownloader/files/43283628"}],
}


def _open(url: str, headers: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def list_files(article_id: int, api: str = API) -> list[dict]:
    """Files of a figshare article: name, size, download_url, md5."""
    try:
        with _open(f"{api}/articles/{article_id}/files?page_size=100") as r:
            files = json.loads(r.read().decode())
    except urllib.error.HTTPError:
        files = None
    if not files:
        with _open(f"{api}/articles/{article_id}") as r:
            files = json.loads(r.read().decode()).get("files", [])
    out = []
    for f in files:
        if f.get("is_link_only"):
            continue
        out.append({"name": f["name"], "size": f.get("size"),
                    "download_url": f["download_url"],
                    "md5": f.get("computed_md5") or f.get("supplied_md5") or None})
    return out


def md5sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None = None, retries: int = 5) -> None:
    """Resumable download. Leaves a .part file behind if interrupted."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"    already present: {dest.name}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if size and have == size:
            break
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with _open(url, hdr, timeout=120) as r:
                if have and r.status != 206:      # server ignored the range
                    have = 0
                mode = "ab" if have else "wb"
                total = (size or 0)
                t0, last = time.time(), time.time()
                with open(part, mode) as f:
                    while True:
                        block = r.read(1 << 22)
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                        if time.time() - last > 15:
                            last = time.time()
                            pct = f"{100 * have / total:5.1f}%" if total else ""
                            print(f"    {dest.name}: {have / 1e9:6.2f} GB {pct} "
                                  f"({have / 1e6 / max(time.time() - t0, 1):.0f} MB/s)",
                                  flush=True)
            if size is None or have == size:
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"    attempt {attempt}/{retries} failed: {e}", flush=True)
            time.sleep(min(60, 5 * attempt))
    final = part.stat().st_size if part.exists() else 0
    if size is not None and final != size:
        raise RuntimeError(f"{dest.name}: got {final} bytes, expected {size}. "
                           "Rerun to resume.")
    if size is None and final < 1024:      # size unknown: an error page, not data
        raise RuntimeError(f"{dest.name}: download returned {final} bytes. The host may "
                           "be blocking automated requests; download it in a browser "
                           "and place it at " + str(dest))
    part.rename(dest)


def resolve_files(name: str, api: str = API) -> list[dict]:
    try:
        files = list_files(ARTICLES[name], api)
    except Exception as e:  # noqa: BLE001
        if name not in FALLBACK_FILES:
            raise RuntimeError(f"figshare API unreachable ({e}) and no fallback URL "
                               f"is known for {name}.") from e
        print(f"  figshare API unreachable ({e}); using the fallback URL")
        files = [dict(f, size=None, md5=None) for f in FALLBACK_FILES[name]]
    print(f"  {len(files)} file(s) in the figshare article:")
    for f in files:
        print(f"    {f['name']:40s} {(f['size'] or 0) / 1e6:10.1f} MB  md5={f['md5']}")
    return files


def fetch_file(f: dict, raw: Path) -> Path:
    """Download one file and check its MD5 against the one figshare publishes."""
    dest = raw / f["name"]
    download(f["download_url"], dest, f["size"])
    f["md5_verified"] = None
    if f["md5"]:
        got = md5sum(dest)
        if got != f["md5"]:
            dest.unlink()
            raise RuntimeError(f"MD5 mismatch for {f['name']}: {got} != {f['md5']}. "
                               "The file was deleted; rerun to download it again.")
        f["md5_verified"] = True
        print(f"    md5 ok: {f['name']}")
    return dest


def fetch_article(name: str, raw: Path, api: str = API) -> list[dict]:
    files = resolve_files(name, api)
    for f in files:
        fetch_file(f, raw)
    return files


def extract_all(raw: Path, work: Path) -> None:
    for z in sorted(raw.glob("*.zip")):
        marker = work / f".extracted_{z.name}"
        if marker.exists():
            continue
        print(f"  extracting {z.name} ...", flush=True)
        with zipfile.ZipFile(z) as zf:
            bad = zf.testzip()            # CRC of every member
            if bad:
                raise RuntimeError(f"{z.name}: corrupt member {bad}")
            zf.extractall(work)
        marker.write_text("ok")


def prepare_fracatlas(out: Path, api: str = API, keep_archives: bool = False) -> dict:
    target = out / "FracAtlas"
    raw, work = out / "_raw_fracatlas", out / "_work_fracatlas"
    if not (target / "images" / "Fractured").is_dir():
        files = fetch_article("fracatlas", raw, api)
        work.mkdir(parents=True, exist_ok=True)
        extract_all(raw, work)
        cands = [p.parent.parent for p in work.rglob("Fractured") if p.is_dir()
                 and p.parent.name == "images" and (p.parent / "Non_fractured").is_dir()]
        if not cands:
            raise RuntimeError("images/Fractured and images/Non_fractured not found "
                               "in the FracAtlas archive")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(cands[0]), str(target))
        (target / "DOWNLOAD_RECORD.json").write_text(json.dumps(
            {"article": ARTICLES["fracatlas"], "files": files,
             "downloaded": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=2))
        shutil.rmtree(work, ignore_errors=True)
        if not keep_archives:
            shutil.rmtree(raw, ignore_errors=True)
    n = {s: len(list((target / "images" / s).glob("*.jpg")))
         for s in ("Fractured", "Non_fractured")}
    print(f"  FracAtlas ready at {target}: {n} "
          f"dataset.csv={'yes' if (target / 'dataset.csv').exists() else 'NO'}")
    return n


def prepare_grazpedwri(out: Path, api: str = API, keep_archives: bool = False) -> dict:
    import csv
    target = out / "GRAZPEDWRI-DX"
    raw, work = out / "_raw_grazpedwri", out / "_work_grazpedwri"
    img = target / "images"
    done = target / ".download_complete"
    if not done.exists():
        files = resolve_files("grazpedwri", api)
        img.mkdir(parents=True, exist_ok=True)
        # One file at a time: download, verify, extract, delete. The release is
        # about 15 GB zipped and as much extracted; holding both does not fit
        # on a free notebook disk. A marker per file makes a rerun resume.
        for f in files:
            marker = target / f".done_{f['name']}"
            if marker.exists():
                print(f"    already processed: {f['name']}")
                continue
            path = fetch_file(f, raw)
            if path.suffix.lower() == ".zip":
                print(f"  extracting {path.name} ...", flush=True)
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path) as zf:
                    bad = zf.testzip()            # CRC of every member
                    if bad:
                        raise RuntimeError(f"{path.name}: corrupt member {bad}")
                    zf.extractall(work)
                for p in work.rglob("*.png"):
                    shutil.move(str(p), str(img / p.name))
                for p in work.rglob("dataset.csv"):
                    shutil.copy(str(p), str(target / "dataset.csv"))
                for d in list(work.rglob("yolov5")):   # label fallback of the loader
                    if d.is_dir() and not (target / "yolov5").exists():
                        shutil.move(str(d), str(target / "yolov5"))
                shutil.rmtree(work, ignore_errors=True)
                if not keep_archives:
                    path.unlink()
            elif path.name == "dataset.csv":
                shutil.copy(str(path), str(target / "dataset.csv"))
            marker.write_text("ok")
        (target / "DOWNLOAD_RECORD.json").write_text(json.dumps(
            {"article": ARTICLES["grazpedwri"], "files": files,
             "downloaded": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=2))
        if not keep_archives:
            shutil.rmtree(raw, ignore_errors=True)
    if not (target / "dataset.csv").exists():
        raise RuntimeError("dataset.csv not found in the GRAZPEDWRI-DX release")
    with open(target / "dataset.csv", newline="") as f:
        stems = {r["filestem"] for r in csv.DictReader(f)}
    have = {p.stem for p in img.glob("*.png")}
    missing = sorted(stems - have)
    # A PNG that dataset.csv does not list is not a labelled radiograph (the
    # release also ships notebooks). Left in images/ it would be read as a
    # negative case, so it is moved aside and counted.
    stray = sorted(have - stems)
    if stray:
        aside = target / "_not_in_dataset_csv"
        aside.mkdir(exist_ok=True)
        for s_ in stray:
            shutil.move(str(img / f"{s_}.png"), str(aside / f"{s_}.png"))
    print(f"  GRAZPEDWRI-DX ready at {target}: {len(have) - len(stray)} radiographs, "
          f"{len(stems)} rows in dataset.csv, {len(missing)} rows without a file, "
          f"{len(stray)} unlisted PNG moved aside")
    if missing:
        raise RuntimeError(f"{len(missing)} images listed in dataset.csv are missing, "
                           f"e.g. {missing[:3]}. Rerun: the download resumes.")
    done.write_text("ok")
    return {"png": len(have) - len(stray), "csv_rows": len(stems), "stray": len(stray)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download FracAtlas and GRAZPEDWRI-DX")
    ap.add_argument("--dataset", choices=["fracatlas", "grazpedwri", "both"], default="both")
    ap.add_argument("--out", default="data")
    ap.add_argument("--api", default=API, help=argparse.SUPPRESS)
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    print(f"free disk under {out}: {free:.0f} GB")
    if a.dataset in ("fracatlas", "both"):
        print("=== FracAtlas (Abedeen et al., Sci Data 10:521, 2023; CC BY 4.0) ===")
        prepare_fracatlas(out, a.api, a.keep_archives)
    if a.dataset in ("grazpedwri", "both"):
        print("=== GRAZPEDWRI-DX (Nagy et al., Sci Data 9:222, 2022; CC BY 4.0) ===")
        if free < 34 and not (out / "GRAZPEDWRI-DX" / "dataset.csv").exists():
            print(f"  WARNING: {free:.0f} GB free; about 34 GB are needed while extracting.")
        prepare_grazpedwri(out, a.api, a.keep_archives)
    print("done.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"\nFAILED: {e}", file=sys.stderr)
        sys.exit(1)
