"""Frozen files: recompute SHA-256 from FROZEN.md and fail on any change, missing file or extra file."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")


def frozen_entries(frozen_md: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in frozen_md.read_text().splitlines():
        m = LINE.match(line)
        if m:
            assert m.group(2) not in out, f"duplicate entry {m.group(2)}"
            out[m.group(2)] = m.group(1)
    return out


def actual_files(root: Path, sub: str) -> set[str]:
    return {
        str(p.relative_to(root))
        for p in (root / sub).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
    }


def mismatches(root: Path, entries: dict[str, str]) -> list[str]:
    bad = []
    for rel, want in entries.items():
        p = root / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != want:
            bad.append(f"changed {rel}")
    for sub in ("src/ftc_stats", "data", "scripts/field"):
        for rel in sorted(actual_files(root, sub) - set(entries)):
            bad.append(f"extra {rel}")
    return bad


def test_frozen_files_unchanged():
    entries = frozen_entries(ROOT / "FROZEN.md")
    assert len(entries) > 100
    assert mismatches(ROOT, entries) == []


def test_weights_match_sha256sums():
    sums = (ROOT / "models/SHA256SUMS").read_text().split("\n")
    pairs = [l.split() for l in sums if l.strip()]
    assert {n for _, n in pairs} == {"yolo_v3det.pt", "yolo11n.pt"}
    for want, name in pairs:
        assert hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() == want, name
    # the frozen track/people.py reads this path
    assert (ROOT / "work/weights/yolo11n.pt").read_bytes() == (ROOT / "models/yolo11n.pt").read_bytes()


def test_detects_one_changed_byte(tmp_path):
    """Fault case: a one-byte change in a scratch copy is reported (the real files stay untouched)."""
    import shutil

    entries = frozen_entries(ROOT / "FROZEN.md")
    for rel in ("src/ftc_stats/track/solve.py", "data/field/params.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tmp_path / rel)
    sub = {k: v for k, v in entries.items() if k in ("src/ftc_stats/track/solve.py", "data/field/params.json")}
    assert [m for m in mismatches(tmp_path, sub) if m.startswith(("changed", "missing"))] == []
    f = tmp_path / "src/ftc_stats/track/solve.py"
    b = bytearray(f.read_bytes())
    b[100] ^= 1
    f.write_bytes(bytes(b))
    assert mismatches(tmp_path, sub) == ["changed src/ftc_stats/track/solve.py"]
    (tmp_path / "src/ftc_stats/extra.py").write_text("x = 1\n")
    assert "extra src/ftc_stats/extra.py" in mismatches(tmp_path, sub)
