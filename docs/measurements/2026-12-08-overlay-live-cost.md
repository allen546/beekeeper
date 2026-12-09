# Live overlay reader: read costs, speed and golden table (2026-12-08)

Module: `src/fieldglass/overlay_live.py` (reader and driver), `clock_phase.py` (clock state machine), `overlay_votes.py` (identity vote, TIP timeline). The frozen readers are `ftc_stats.stage1` `locate`, `clock`, `header`, `overlay_id`, `identify`, `tip_counter`, `candidates`, `verify`. No new thresholds.

## Read costs (Mac M1 Pro, one core, frames already decoded)

Command: `uv run python scripts/overlay_cost.py q010_q013.ts START 150` at PTS 340 (TELEOP-like, 131 frames) and 700. Raw output: `~/Desktop/fieldglass-data/overlay_test/run2/cost_340.json`, `cost_700.json`. Median ms per read (p95 in brackets), PTS 340 / PTS 700:

| item | ms per read | cadence chosen | cost per second of video at 12.5 fps |
|---|---|---|---|
| find_clock_box (full frame, incl. BGR to RGB) | 15.1 (17.7) / 12.9 (13.1) | once per second, only until calibrated (and after a bar loss of 5 s) | 0 in a match |
| bar_at (strip crop 216 x 120) | 2.6 (5.1) / 2.4 (2.6) | every frame | 33 ms |
| clock read_box | 1.0 (1.2) / 0.9 (1.0) | every frame (needed for the start bound: 0.1 s between reads at 30 fps source) | 12 ms |
| tips read_tips (bar rows only) | 1.9 (2.5) / 1.8 (2.0) | every frame while a match is on | 24 ms |
| header read | 2.8 (3.8) / 2.5 (2.9) | every 2 s from 2 s after the start (the lab's keyframe votes), until the identity is decided | about 1 ms |
| teams read_bar | 11.5 (16.3) / 10.9 (11.3) | same as header | about 6 ms |
| whole `OverlayReader.feed`, per frame | 5.5 (12.8) / 5.3 (9.4) | | 66 ms of 1000 ms (6.6 % of one core) |

Reader alone on the golden window (below): 13,284 frames, 69.2 s inside `feed()`, so 192 frames per second, 15 times the 12.5 fps stream (`run2/log.txt`, field `reader_fps`). With the decoder running at the same time the whole run took 80.1 s wall (166 frames per second end to end). A first run of the same file, while other jobs ran on the Mac, took 118.7 s (92 fps): the reader speed depends on what else runs. The reader needs about 6.6 % of one core at 12.5 fps. The clock is read on every selected frame because the start bound is the gap between two reads; TIP is read on every frame because it costs 1.9 ms and gives 0.1 s change times.

## Golden: Hangzhou CNHAQ1, 2026-11-28, raw `8250980/082505_006.ts`

Window: `ffmpeg -copyts -ss 240 -to 1570 -c copy -map 0:v:0` on the Pi, file `/mnt/ftc-store/store/staging/fieldglass_test_2026-12-08/overlay/q010_q013.ts` (690.7 MB), copy `~/Desktop/fieldglass-data/overlay_test/q010_q013.ts`. Frame PTS 243.134 to 1571.5 s (22.1 min), holding Q010 to Q013. Time base: `-copyts` keeps the raw file's timestamps, so the window's PTS equal the raw PTS of the lab manifest (`raw_start_s`, `raw_end_s`); no conversion. I checked it: the packet at PTS 300.134 exists in both files. The cut is video only: with the audio kept, the audio starts 2 s before the first video packet and ffmpeg's 0.5 s analyze limit in `FrameSource` finds no video parameters (the frame source then fails with "Output file does not contain any stream"). Open for the frames.py owner: a segment whose first audio packet is far before the first video packet needs the probe to be longer.

Reference: lab clip manifest `/mnt/ftc-store/store/clips/manifest.jsonl` (start from the hand-icon frame minus 30 s, `start_err_s` 0.0167), FTCScout cache `data/ftcscout_cache/2026/CNHAQ1.json` of the lab repo, field `scores.<alliance>.tips` (equals `autoHiveTips + dcHiveTips`). Both are copied in `tests/data/overlay_live/golden_cnhaq1_q010_q013.json`. The manifest start comes from the same overlay clock, so it is the lab reader's value, not an independent measurement. Events: `run2/events.jsonl`; table: `scripts/overlay_golden.py run2/events.jsonl` (`run2/table.md`).

| match | video id | teams = FTCScout | start video first (method) | start video final | manifest start | error first / final (s) | end video / manifest | TIPs video red/blue | TIPs FTCScout red/blue |
|---|---|---|---|---|---|---|---|---|---|
| CNHAQ1-Q010 | Q010 | yes | 292.884 +-0.050 leave_2:30 | 292.884 +-0.050 leave_2:30 | 292.900 | -0.016 / -0.016 | 450.934 / 450.934 | 4/5 | 4/5 |
| CNHAQ1-Q011 | Q011 | yes | 647.584 +-0.050 leave_2:30 | 647.584 +-0.050 leave_2:30 | 647.567 | +0.017 / +0.017 | 805.634 / 805.600 | 0/7 | 0/7 |
| CNHAQ1-Q012 | Q012 | yes | 1003.684 +-0.050 leave_2:30 | 1003.684 +-0.050 auto_end | 1003.667 | +0.017 / +0.017 | 1161.734 / 1161.700 | 3/11 | 3/11 |
| CNHAQ1-Q013 | Q013 | yes | 1366.084 +-0.050 leave_2:30 | 1366.084 +-0.050 leave_2:30 | 1366.134 | -0.050 / -0.050 | 1524.234 / 1524.167 | 10/5 | 10/5 |

Notes. All four starts are within 0.05 s of the manifest (bound asked: 0.2 s). The provisional start (clock leaves 2:30, start = tick - 1.0 s) and the AUTO-end start agree within the 0.1 s read gap in all four matches (no `start_conflict` event), so the final value changed only in the method label of Q012. The identity was decided after 5 reads (about 10 s after the start) in all four. The TIP counts at the end equal FTCScout in all four matches, on both alliances. TIP change times are in the output of `scripts/overlay_golden.py` (every change carries `err_s` 0.1 s: the gap between the last read of the old value and the first read of the new one). Four matches on one event and one camera layout are a small sample: they do not show that other venues work (the lab readers were built on 8 events; CNHAQ1 Q003 and Q005 strips are among their design set).

Unit tests: `tests/test_overlay_live.py` (18). Golden pytest: `tests/test_overlay_live_golden.py` (3, Q010 only, about 15 s). Faults shown to fail: leave-2:30 offset 1.0 changed to 1.5 (golden start test and the full-match unit test fail); TIP confirm changed from 2 reads to 1 (flicker test fails).
