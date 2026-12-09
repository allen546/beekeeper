"""beekeeper.weights: the hash check refuses a wrong file (and deletes it) and keeps the listed one; the URL honours HF_ENDPOINT."""
from __future__ import annotations

import hashlib

import pytest

from beekeeper import weights as W


@pytest.fixture
def sums(tmp_path):
    s = tmp_path / "SHA256SUMS"
    s.write_text(f"{hashlib.sha256(b'weights').hexdigest()}  m.pt\n")
    return s


def test_check_keeps_listed_file(tmp_path, sums):
    f = tmp_path / "m.pt"
    f.write_bytes(b"weights")
    W.check(f, "m.pt", sums)
    assert f.exists()


def test_check_refuses_and_deletes_wrong_file(tmp_path, sums):
    f = tmp_path / "m.pt"
    f.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        W.check(f, "m.pt", sums)
    assert not f.exists()


def test_unlisted_name_raises(tmp_path, sums):
    with pytest.raises(KeyError):
        W.expected("other.pt", sums)


def test_repo_sums_list_both_models():
    assert len(W.expected("yolo_v3det.pt")) == 64 and len(W.expected("yolo11n.pt")) == 64


def test_local_models_match_sums():
    for name in ("yolo_v3det.pt", "yolo11n.pt"):
        p = W.MODELS / name
        if p.exists():
            assert W.sha256(p) == W.expected(name)


def test_detector_url_uses_endpoint(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert W.detector_url().startswith("https://hf-mirror.com/allen546/beekeeper-robot-detector/resolve/")
    monkeypatch.delenv("HF_ENDPOINT")
    assert W.detector_url().startswith("https://huggingface.co/")
