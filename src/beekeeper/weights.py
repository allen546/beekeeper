"""`beekeeper weights`: fetch the two model files and check them against models/SHA256SUMS.

- Robot detector `yolo_v3det.pt`: from the Hugging Face model repo DETECTOR_REPO at the pinned DETECTOR_REVISION
  (standard library download; set HF_ENDPOINT to use a mirror, for example https://hf-mirror.com).
- Person detector `yolo11n.pt`: Ultralytics downloads it itself (its v8.3.0 release asset). The frozen people module
  reads `work/weights/yolo11n.pt`, so a copy goes there too.

A file whose SHA-256 differs from models/SHA256SUMS is deleted and the command fails: it is never used.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "models"
PERSON_COPY = REPO / "work" / "weights" / "yolo11n.pt"
DETECTOR_REPO = "allen546/beekeeper-robot-detector"
DETECTOR_REVISION = "47e6b22c6227ad986eb56345f8c4bc2083584110"   # model repo commit of the first upload (2026-12-09)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected(name: str, sums: Path = MODELS / "SHA256SUMS") -> str:
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == name:
            return parts[0]
    raise KeyError(f"{name} is not listed in {sums}")


def check(path: Path, name: str, sums: Path | None = None) -> None:
    """Raise ValueError (and delete the file) when its SHA-256 is not the listed one."""
    got, want = sha256(path), expected(name, sums or MODELS / "SHA256SUMS")
    if got != want:
        path.unlink()
        raise ValueError(f"{name}: SHA-256 {got} is not the listed {want}; file deleted")


def detector_url(endpoint: str | None = None) -> str:
    base = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{base}/{DETECTOR_REPO}/resolve/{DETECTOR_REVISION}/yolo_v3det.pt"


def fetch_detector() -> Path:
    out = MODELS / "yolo_v3det.pt"
    if not out.exists():
        tmp = out.with_suffix(".part")
        with urllib.request.urlopen(detector_url(), timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(out)
    check(out, "yolo_v3det.pt")
    return out


def fetch_person() -> Path:
    out = MODELS / "yolo11n.pt"
    if not out.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        got = Path(attempt_download_asset(str(out)))
        if got.resolve() != out.resolve():
            shutil.move(str(got), out)
    check(out, "yolo11n.pt")
    PERSON_COPY.parent.mkdir(parents=True, exist_ok=True)
    if not PERSON_COPY.exists() or sha256(PERSON_COPY) != expected("yolo11n.pt"):
        shutil.copyfile(out, PERSON_COPY)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="beekeeper weights", description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    try:
        for p in (fetch_detector(), fetch_person()):
            print(f"ok {p.relative_to(REPO)} sha256 {sha256(p)}")
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
