"""Fetch, verify and convert the ImageNet weights used by the study.

EfficientNet-B0 and ResNet-50 use the timm release files hosted on GitHub
(the same files as the CPU run of 18 November 2026, checked by SHA-256).
The EfficientNet-B0 file uses timm's key names; it is mapped to torchvision's
layout tensor by tensor, in order, with every shape checked. VGG16 uses the
torchvision IMAGENET1K_V1 file.

Usage
-----
    python scripts/get_pretrained_weights.py --out weights
Writes <out>/WEIGHTS.json with, per architecture: the path to pass as
``model.weights_path`` (or null if the file could not be obtained), the source
URL, the SHA-256 of the downloaded file and a content digest of the tensors.
The exit code is 0 even when a file is missing: the caller decides.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TIMM = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/"
SOURCES = {
    "efficientnet_b0": {
        "url": TIMM + "efficientnet_b0_ra-3dd342df.pth",
        "sha256": "3dd342dfa1fee25ae65e7bbdf8998cad6e45d6e77e69d580f0bd14d3eeb0b3f3",
        "layout": "timm",
        "label": "timm efficientnet_b0 (RandAugment recipe), ImageNet-1k",
        "tensor_digest_cpu_run": "cdbd6ef60086740d3300fafb0ddf3c839f1bf1368f76ed20faff3cbbccf90732",
    },
    "resnet50": {
        "url": TIMM + "resnet50_ram-a26f946b.pth",
        "sha256": "a26f946bdcb2e618263d03d8b60b66a26f7788dbadc1940c315b2bf62020a3e7",
        "layout": "torchvision",
        "label": "timm resnet50 (RandAugment + AugMix recipe), ImageNet-1k",
        "tensor_digest_cpu_run": "81ceee049ed2b0370564e2eea80f1a3621b144847ce53b9ddcc6180892d30444",
    },
    "vgg16": {
        "url": "https://download.pytorch.org/models/vgg16-397923af.pth",
        "sha256": None,                       # checked by its 8-character prefix below
        "sha256_prefix": "397923af",
        "layout": "torchvision",
        "label": "torchvision vgg16 IMAGENET1K_V1",
    },
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_digest(sd: dict) -> str:
    """SHA-256 over names, shapes and values; independent of the file format."""
    h = hashlib.sha256()
    for k in sorted(sd):
        if k.endswith("num_batches_tracked"):
            continue
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def timm_efficientnet_b0_to_torchvision(src: dict) -> dict:
    """Rename timm's EfficientNet-B0 tensors to torchvision's names.

    Both libraries register the tensors in the same order (stem, the MBConv
    blocks with expand, depthwise, squeeze-excitation and project parts, head,
    classifier). The mapping is positional; a shape mismatch at any position
    raises, so a different architecture cannot be loaded by accident.
    """
    from torchvision import models

    ref = models.efficientnet_b0(weights=None).state_dict()
    tv = [(k, v) for k, v in ref.items() if not k.endswith("num_batches_tracked")]
    tm = [(k, v) for k, v in src.items() if not k.endswith("num_batches_tracked")]
    if len(tv) != len(tm):
        raise ValueError(f"tensor count differs: torchvision {len(tv)}, file {len(tm)}")
    out = {}
    for (kt, vt), (ks, vs) in zip(tv, tm):
        if tuple(vt.shape) != tuple(vs.shape):
            raise ValueError(f"shape mismatch at {kt} <- {ks}: {tuple(vt.shape)} vs {tuple(vs.shape)}")
        out[kt] = vs.detach().clone()
    return out


def download(url: str, dest: Path, timeout: int = 120) -> None:
    """Fetch a file. An interrupted transfer is continued from the bytes
    already on disk at the next call (HTTP Range), so a slow or unstable
    connection does not have to deliver 500 MB in one piece."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "fracture-cdss/1.0"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:                 # the part on disk does not fit the file: start again
            tmp.unlink()
            return download(url, dest, timeout)
        raise
    with r:
        resumed = bool(have) and r.status == 206
        expected = int(r.headers.get("Content-Length") or 0)
        got = 0
        total = expected + (have if resumed else 0)
        shown = 0
        with open(tmp, "ab" if resumed else "wb") as fh:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
                if total > 60e6 and got - shown >= 50e6:       # a sign of life on a slow line
                    shown = got
                    print(f"   {dest.name}: {((have if resumed else 0) + got) / 1e6:.0f} of "
                          f"{total / 1e6:.0f} MB", flush=True)
    if expected and got < expected:                # connection closed early: keep the part for the next call
        raise ConnectionError(f"{dest.name}: transfer stopped after {got} of {expected} bytes")
    tmp.replace(dest)


def obtain(arch: str, out: Path, retries: int = 6) -> dict:
    spec = SOURCES[arch]
    raw = out / Path(spec["url"]).name
    rec = {"architecture": arch, "source": spec["label"], "url": spec["url"],
           "weights_path": None, "error": None}
    err = None
    for _ in range(retries):
        try:
            if not raw.exists():
                download(spec["url"], raw)
            got = file_sha256(raw)
            want, prefix = spec.get("sha256"), spec.get("sha256_prefix")
            if (want and got != want) or (prefix and not got.startswith(prefix)):
                raw.unlink()
                raise ValueError(f"SHA-256 mismatch for {raw.name}: {got}")
            rec["file_sha256"] = got
            err = None
            break
        except Exception as e:                      # network errors must not end the run
            err = repr(e)
    if err:
        rec["error"] = err
        return rec
    sd = torch.load(raw, map_location="cpu", weights_only=True)
    if spec["layout"] == "timm":
        sd = timm_efficientnet_b0_to_torchvision(sd)
        final = out / f"{arch}_imagenet_timm_as_torchvision.pth"
        torch.save(sd, final)
    else:
        final = raw
    from src.models import build_model
    build_model(arch, pretrained=True, weights_path=str(final))     # refuses a partial fit
    digest = state_dict_digest(sd)
    rec.update(weights_path=str(final), tensor_digest=digest)
    if spec.get("tensor_digest_cpu_run"):
        rec["identical_to_cpu_run_of_2026_11_18"] = digest == spec["tensor_digest_cpu_run"]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights")
    ap.add_argument("--archs", nargs="+", default=list(SOURCES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = {a: obtain(a, out) for a in args.archs}
    (out / "WEIGHTS.json").write_text(json.dumps(records, indent=1))
    for a, r in records.items():
        print(f"{a:16s} {'ok ' if r['weights_path'] else 'MISSING'} "
              f"{r.get('file_sha256', '')[:16]} {r['error'] or ''}")


if __name__ == "__main__":
    main()
