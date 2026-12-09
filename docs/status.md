# Status (2026-12-09)

Name: "beekeeper" (Allen, 2026-12-09), renamed from the working name "fieldglass": package `src/beekeeper/`, commands `beekeeper` and `beekeeper-batch`, repo `~/Desktop/beekeeper`, data `~/Desktop/beekeeper-data`, Pi code copy `staging/beekeeper_code/`. Old measurement files and the Pi test folder `fieldglass_test_2026-12-08` keep the old name. Roles (Allen, 2026-12-09): the receiver end and the inference end are different machines; code and docs name the role, not the host. Package `beekeeper.receiver` is now `beekeeper.receiver`, component IDs P1–P2 are R1–R2 and M1–M7 are I1–I7.

## Done and checked (lead reran each part's tests)

| Part | Commit | Checked result |
|---|---|---|
| Frozen tracker, weights, env | 6a2c0b1 | Golden CNHAQ1-Q007: tracks.json and analytics.json byte-identical to the lab run (`cmp`). Full suite 373 passed, 1 skipped, 188.6 s (after aa5ddf3). |
| Receiver server + inference mirror (R2, I1) | 66b5d1c | tests/receiver (then named tests/pi) 9 passed. Real Pi → Mac: SHA-256 equal; transport delay median 0.17–0.26 s, p95 0.30–0.36 s (±0.1 s clock offset); catch-up after a 60 s outage 6.9 s (one run). |
| Frame source (I2) | d439d8c | 9 passed. Same frames and pixels as `iter_frames`; decoder lag median 0.51 s, p95 0.66 s (paced replay). |
| Overlay reader (I3) | ce1b6ee | 21 passed. Q010–Q013 Hangzhou: IDs and teams right, starts within 0.05 s of the lab manifest (same clock, not independent), TIP counts equal FTCScout. |
| Scheduler (I6) | 5b209e8 | 14 passed (synthetic day only; real job times not measured). |
| Stats + event table (I5) | 3d2a61b | 19 passed. Golden LEAVE/PARK 12 of 12 agree with FTCScout. TIP times in the golden test are synthetic. |
| Live tracker (I4) | aa5ddf3 | tests/live 22 passed. Live detections = batch (1616/1616); final tracks byte-identical; final pass 47 s vs 211 s. Delay with a known registration: median 2.37 s, p95 3.47 s. With the live plate: first 12 s of a match wait (17 s delay). One clip, one run each. |

## Integration (I7a): PARTIAL, commit f4b12ea

- Built: `beekeeper` CLI (live, batch, mirror, backlog), `live_main.py`, `live_glue.py` (overlay events to the scheduler's MatchEvent and to TipChange; matches over 2 segments), `live_worker.py` (last good registration of the room and view, checked against the live plate at start + 12 s; switch above 2 in; atomic `snapshot.json` after each solve), `live_backlog.py` (each job its own process, killed at a match start). frames.py: retry once with probe 16M/8M for audio-first streams (reproduced on a real cut). stats_live: no HIVE visit while still for more than 10 s. New tests: 58 passed in the fast set (lead rerun).
- Smoke run 1 (200 s replay, Q010): the match was found with the right ID and teams; 652 position lines, 15 solves, 9 TIP events. Flaws: a false `skip_to_live` about every 8 s (rule fixed), a crash at the segment boundary (fixed, not rerun), match start method `coarse` (±0.5 s) instead of `leave_2:30` (explained 2026-12-09: a run 2 scan record, see below).
- Done 2026-12-09 (battery session, no heavy runs): `docs/runbook.md` (from the code and run 2 logs; not yet followed end to end); `@pytest.mark.slow` on 40 tests (real-video golden tests and the per-reference SIFT test in tests/field/test_final.py), so the default run is 361 passed, 1 skipped, 40 deselected in 88 s (was about 3 min); 3 probe-retry tests on a synthetic audio-first stream in tests/test_frames.py, including a fault case (same small probe on retry must fail); the `coarse` start explained (runbook, Known effects): it came from smoke run 2's backlog scan of run 1's leftover segment, which starts 115 s into Q010, so `coarse` is the right output there; the live match in run 2 got `leave_2:30` ±0.05 s.
- Slow tests run 2026-12-09 after the beekeeper and role renames: `uv run pytest -m slow -q -rs`, 40 passed, 362 deselected, 0 skipped, 183.8 s (log `~/Desktop/beekeeper-data/slow_2026-12-09.log`, count line).
- **Smoke run 3, local (2026-12-09, commit c7d65fe):** both ends on this Mac (receiver server on 127.0.0.1:18900 plus replay; Allen: the link to the Pi is slow, and Guangzhou runs both ends on the laptop). Input `~/Desktop/beekeeper-data/overlay_test/q010_q013.ts` (video only, raw 082505_006.ts cut from 240 s, copyts), `--start-s 37 --duration-s 200 --segment-s 120`; segments 125.0 s + 70.4 s. Output `~/Desktop/beekeeper-data/smoke3_local/` (not in git). Results, one run: exit 0, `run_record.json` errors, gaps, skips, manual all empty. CNHAQ1-Q010 found, teams right (red 8347 24255, blue 24567 27570). Start: live `coarse` ±0.5 s at first (live reading began at match t 8.5 s, the known plate wait), then `auto_end` ±0.05 s; not `leave_2:30` (cause not checked). Segment switch inside the match: tracking went on in segment 001 (journal `cover` records). Team identity from match t 17.2 s. TIPs (overlay) red 4, blue 5 = FTCScout 4, 5. LEAVE/PARK 10 of 12 agree; TELEOP park disagrees for 8347 and 27570 (tracks no, FTCScout yes; reported value is FTCScout; not checked by eye). Live delay (lines.jsonl, wall_written − wall_frame, 4,948 lines): median 2.79 s, p95 6.90 s; it grows through the match: match t 40–60 s median 1.31 s, 140–160 s median 5.36 s, so the live tracker fell behind real time by about 4 s per 100 s (on AC power; local receiver load small but not measured; no baseline over the real link yet). Final stats 150 s after match end (16 s waiting for the segment tail plus a 131 s final pass). Localhost transport says nothing about the link. **Cause of the growing delay (2026-12-09, from the same lines.jsonl):** not a CPU shortage. Frame to detection stays about 0.2 s all match. Each rolling solve (every `solve_every_s` = 2 s) runs the frozen chain on all detections since match start, so one solve takes 0.57 s at the start and 3.29 s at the end (2.83 s of it the MILP path solve). A line waits for the next solve and then its run, so delay is about 2 × solve time; work does not queue (a slow solve skips steps), and it resets at each match. Bounded at about 7 s at match end; misses the "compute + about 2 s" target late in a match. **Fixed 2026-12-09** (Allen: fix now): windowed rolling solve, `live_window.py`, 30 s. Golden live run: solve 0.22–0.31 s at match end (full: 1.53–2.02 s), steady delay median 2.15 s, p95 3.22 s (full: 3.24, 4.57), no growth (2.51 → 1.90 s by bin), identity ≥ 0.999 per bin from 40 s. Details: `docs/measurements/2026-12-09-windowed-solve.md`. **Smoke run 4** (local, same setup as run 3, commit ee9b8bc, output `~/Desktop/beekeeper-data/smoke4_local/`): exit 0, no errors, gaps or manual items; Q010 and teams right; start `auto_end` ±0.05 s; TIPs 4/5 = FTCScout; solves 61 window, 20 full (first part), 0 failed; solve 0.79–0.99 s at match end (golden run: 0.22–0.31 s; cause of the difference not checked); delay median by bin 1.46 s (40–60 s) → 1.84 s (140–160 s), from 40 s median 1.79 s, p95 2.88 s; final stats 142 s after match end. **Anomaly:** TELEOP park disagreements changed between runs (run 3: 8347, 27570; run 4: 24567). The final pass does not use the live solve, so the window is not the cause; segment cut points differ between replays (guess, not checked). Park verdicts on Q010 look unstable; check the match end by eye.
- Not done: a clean smoke rerun with delay numbers; a live end-to-end test of `stream_ended`, kill and restart, the link cut, and the 2-segment final pass.
- Design point: live detections are reused in the final pass only when the live H equals the batch H bit for bit. That will be rare, so most final passes run the full batch (about 150-210 s).
- Receiver (Pi): `fieldglass_test_2026-12-08/smoke/` holds old segments (run 1 plus an aborted run 2). The next smoke run needs a new empty folder. Updated serve.py and replay.py are in `beekeeper_code/`.

## Next (in order)

1. Finish I7a: slow tests done (40 passed, 2026-12-09); clean smoke rerun by `docs/runbook.md` in new receiver and inference folders (delay numbers, segment switch, `stream_ended`).
2. Full end-to-end run (lead runs it, about 25 min): runbook commands; raw `082505_006.ts`, start 240 s, 1340 s, 600 s segments, Q010–Q013, an inference-end kill covering Q012, a 60 s mirror cut during Q011. Then a fresh verifier agent: every match final, TIPs and LEAVE/PARK vs FTCScout, delay median/p95, the missed Q012 found by the backlog.
3. Before Dec 12: Allen's fresh Douyu cookie (old one expired 12-08; the last one lasted about 6 days, so an export on 12-09 or later should cover 12-12 and 12-13; check the expiry fields after export); CNSHQ3/4 field views (November CNSHQ1/2 refs, or Allen marks one view after the first match).

## Open items

- Live identity appears about 40 s into a match (after a decisive sign read).
- Real-time factor 1.18–1.96 busy seconds per stream second (threads overlap; each run kept pace). Person detection is shed to every 2nd frame live.
- `skip_to_live` can leave a gap up to one GOP (about 8 s at Hangzhou).
- Recorder retype into this repo: after Dec 13; needed before Guangzhou (Dec 26): both ends on the laptop, separate backup recorder on the Pi (Allen, 2026-12-09; docs/architecture.md "Ends").

## Files outside git (delete only with Allen's go)

- Pi: `/mnt/ftc-store/store/staging/fieldglass_test_2026-12-08/` (live, live2, live3, aux, frames, overlay 690.7 MB, smoke) and `/mnt/ftc-store/store/staging/beekeeper_code/`.
- Mac: `~/Desktop/beekeeper-data/` (clips, golden, mirror_test, frames_test, overlay_test, live_track, smoke).
- Weights exist only on this Mac (`models/`, `work/weights/`).

## Public release (2026-12-09, Allen: public repo, AGPL-3.0, fresh history)

- GitHub `allen546/beekeeper`, public, one fresh first commit; the full local history is on the local branch `private-history-2026-12-09` (not pushed). Machine details moved to `CLAUDE.local.md` (gitignored); runbook uses `$RECEIVER_SSH` / `$RECEIVER_HOST`. Frozen `data/` and `tests/data` keep their old local paths (changing them breaks the freeze hashes).
- Robot detector on Hugging Face `allen546/beekeeper-robot-detector` (public, AGPL-3.0, model card), commit `47e6b22c`; SHA-256 checked after upload and after a download through the pinned link. `beekeeper weights` fetches it and lets Ultralytics fetch `yolo11n.pt` (its HF copy `Ultralytics/YOLO11` has our SHA-256).
- Stats dataset: NOT published. Building it found that tracks-derived LEAVE/PARK agree with FTCScout in only 71–82 % (`docs/measurements/2026-12-09-leave-park-282.md`). Release waits for Allen. Builder: `scripts/build_stats_table.py`; card draft not written.

## Plan for the first live run (Allen, 2026-12-09)

Bugs are fixed during the first live run, Shanghai CNSHQ3/4, Dec 12–13, not held back before it. Known items to work on there:

1. Tracks-derived LEAVE/PARK (71–82 % agreement with FTCScout over 282 matches, `docs/measurements/2026-12-09-leave-park-282.md`) is **not a bug to fix now** (Allen, 2026-12-09): PARK is judged on the robot's chassis in the zone, and the tracks have one floor point per robot, so they cannot match until the chassis outline is measured. FTCScout's values stay the output.
2. Early-match live delay (about 11 s in 0–20 s, 2–5 s in 20–40 s) while the registration is pending.
3. Match start method `auto_end` instead of `leave_2:30` in smoke runs 3 and 4 (cause not checked).
4. Stats dataset release: open (Allen). If released, the LEAVE/PARK columns are FTCScout's, and the tracks' values are labelled as point-based.
