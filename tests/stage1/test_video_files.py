from ftc_stats.stage1 import video


def test_file_list_skips_part_and_non_video(tmp_path, monkeypatch):
    monkeypatch.setenv("FTC_RAW_ROOT", str(tmp_path))
    monkeypatch.delenv("FTC_SSH", raising=False)
    (tmp_path / "EV" / ".part").mkdir(parents=True)
    (tmp_path / "EV" / ".part" / "x.mp4").write_bytes(b"")
    (tmp_path / "EV" / "a.ts").write_bytes(b"")
    (tmp_path / "EV" / "b.mp4").write_bytes(b"")
    (tmp_path / "EV" / "b.mp4.sha256").write_bytes(b"")
    assert video.file_list("EV") == ["EV/a.ts", "EV/b.mp4"]
