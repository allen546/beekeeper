# beekeeper: live robot tracking from the event stream

Name: "beekeeper" (Allen, 2026-12-09; fits the BIOBUZZ theme). It replaces the working name "fieldglass" (2026-12-08). Old measurement files and the Pi folder `fieldglass_test_2026-12-08` keep the old name.

Status: live plan, 2026-12-08 (Allen: "real-time tracking", "freeze the weights and the tracker", "a new fresh repo", "a Pi end and a Mac end"; renamed by role 2026-12-09: "the receiver end is different from the inference end", "it should not be named as pi and mac", "if anything was lost, use spare time to catch up"). The lab repo is `~/Desktop/ftc-robot-stats` (frozen source: commit 78d2c0a).

## Goal

Track the 4 robots of each match while the stream runs, and make Level 0 + 1 stats (see the lab repo `docs/scouting-plan.md`, section "Cheapest plan").

- **Delay target.** A robot position for a frame appears at most "tracking compute + about 2 s" after the frame reaches the receiver. It stays a live stream: no waiting for match end or segment end.
- **Use:** CNSHQ3/4 Dec 12–13 (dry run, Shanghai), CNCHQ1/2 Dec 19–20 (Changsha).
- **Nothing is lost.** The receiver keeps every byte. When the inference end or the link drops, the inference end catches up from the receiver's copy in spare time (between matches, or after the event).

## Frozen parts (do not change)

- `src/ftc_stats/`: a byte-for-byte copy of the tracker and the modules it needs, from the lab repo at 78d2c0a. `FROZEN.md` lists the SHA-256 of each file. A test checks the hashes. New code imports from it and never edits it.
- Weights: robot detector `yolo_v3det.pt` and person detector `yolo11n.pt`, in `models/` (not in git), with `models/SHA256SUMS` in git.
- Package versions: pinned in `pyproject.toml` to the versions of the env that made the lab results (Python 3.12).
- Field and overlay data: `data/field/`, `data/overlay/` copied as is.

The batch tracker (`beekeeper batch`, the lab `scripts/run_match.py`) is the reference. The final result of each match comes from it. The live tracker is a faster view of the same functions.

## Ends (roles, not machines)

The receiver end and the inference end are different machines (Allen, 2026-12-09). Code, commands and docs name the role, never the host, so either end can move to another machine.

- **Receiver end:** records and keeps the stream; serves it to the inference end. It never runs models. Now: a Raspberry Pi (4 cores, 8 GB, Python 3.13, store `/mnt/ftc-store`).
- **Inference end:** mirrors the stream, runs the models and the stats. Now: the Mac (M1 Pro, 16 GB).

Deployment per event (Allen, 2026-12-09):

- Shanghai (CNSHQ3/4, Dec 12–13) and Changsha (CNCHQ1/2, Dec 19–20): receiver = Pi, inference = Mac, over the link.
- Guangzhou (CNGUQ1/2, Dec 26–27): the link to the Pi is likely slow. Both ends run on the laptop (Mac), and the Pi runs a separate recorder as a backup copy. This needs the recorder on the Mac (the recorder retype below) and a cookie copy on the Mac for that job (delete it after). The Pi copy feeds catch-up after the event if the laptop loses data.

## Data flow

```
Douyu ──recorder──▶ receiver LIVE_DIR/<date>/<room>/<HHMMSS>_NNN.ts (grows while open) + manifest.jsonl (one line per closed segment)
                      │  beekeeper-receiver serve  (HTTP, read-only)
                      ▼
inference  mirror/<same path>  (append-only copy, resumes by byte offset)
                      │  frame source follows the growing file
                      ▼
     match state (overlay clock, header, teams)  ──▶  live tracker  ──▶  live stats + live feed
                      │
                      └── at match end: final pass = frozen batch tracker on the mirror  ──▶  final stats, event table
```

## Components and contracts

### R1. Recorder (receiver)

For Dec 12–13 the recorder is the existing tool (on the Pi now: clone `/mnt/pi-data/ftcscout-live`, commit 9604e44, cron installed). It is tested; we do not replace it before the event. It writes 1800 s segments. Retyping it into beekeeper is a later task (after Dec 13).

Test input: `beekeeper.receiver.replay` (copied from the lab `src/ftc_stats/live/replay.py`) plays a recorded `.ts` at real time into the same layout.

### R2. Segment server (receiver): `beekeeper-receiver serve`

Standard library only. Read-only on LIVE_DIR.

- `GET /segments` → JSON `{"now_utc", "segments": [{"path", "size", "closed", "manifest"}]}`. `path` is relative to LIVE_DIR. `closed` is true when manifest.jsonl has its line; `manifest` is that line or null.
- `GET /seg/<path>?from=N` → bytes from offset N. If the segment is open, the response follows the file as it grows (poll about 0.2 s) and ends when the segment is closed and all bytes are sent. Chunked transfer.
- `GET /seg/<path>?from=N&to=M` → bytes [N, M). For catch-up.
- `GET /sha/<path>` → SHA-256 of a closed segment (cached in a sidecar under a cache dir, never in LIVE_DIR).
- Each chunk send is logged with receiver wall time and byte offset (sampled), so the transport delay can be measured.

### I1. Mirror (inference): `beekeeper mirror`

- Copies each segment to `MIRROR/<path>`, append only. A state file per segment holds the bytes held.
- On a dropped link it reconnects with `from=<bytes held>`. So the mirror has no holes: it is only behind.
- When it is behind, it fetches at full link speed (catch-up). The newest segment comes first; older ones fill in after.
- At segment close: size equals the receiver size, and the SHA-256 equals `/sha`. A mismatch is status `manual` with the reason; never overwrite.

### I2. Frame source (inference)

- One persistent ffmpeg decoder follows a growing mirror file. It yields frames at the analysis canvas 1280×720, with the source PTS.
- Frame selection is the same rule as the frozen `clip_reader.iter_frames` (minimum step 1/fps by source PTS). Golden test: on a finished file, the frames and times equal `iter_frames`.
- Wall time of a frame = segment start (manifest `start_utc`, or the file name before close) + PTS.

### I3. Match state (inference)

- Reads the overlay clock with the frozen stage1 reader. Phases: pre, AUTO, transition, TELEOP, end.
- Match start: the first frame where the clock leaves 2:30 (the lab method). Match end: 0:00 in TELEOP.
- Identity: match header and the 4 team numbers from the overlay (frozen `stage1.identify` votes). FTCScout schedule only confirms. No silent fallback: an unread match gets a timestamp ID and status `manual` for identity.

### I4. Live tracker (inference)

- Per selected frame (12.5 fps): frozen robot detection (`track.detect.predict_batch`, `classify_box`) and person detection.
- Every few seconds: the frozen solve chain (`seed_starts`, `build_tracklets`, `anchor_tracklets`, `build_edges`, `solve_milp_paths`, `bridge_and_assemble`) on the detections so far → provisional tracks.
- Windowed rolling solve (`live_window.py`, 2026-12-09; `LiveConfig.window_s` = 30 s): after the first team solve, a solve uses only the last 30 s of detections, seeded by the 4 robots' detections at the window start from the previous solve, with identity carried over; rows before the window stay. Cost per solve stays about 0.2–0.3 s, so the delay does not grow with match time. When no window fits (first 38 s, teams changed, no clean seed time), the solve runs full and its solve record gives the reason. Live identity errors before the window are not corrected live; the final pass is the result. Evidence: `docs/measurements/2026-12-09-windowed-solve.md`.
- Field registration: from the frozen `register_clip_plate`. Before match start it uses the last good registration of the same room and view, or a plate from pre-match frames. If neither passes the self-check, status `manual` and no live tracks; the final pass still runs.
- Equality test: at match end, the live detections equal `detect_clip` on the same file (same frames, same boxes).

### I5. Live stats (inference)

- Level 0 from the tracks: frozen `stats.analytics.analyze_match_tracks`, live on the provisional tracks, final on the final tracks.
- Level 1: alliance TIP timeline from the frozen `stage1.tip_counter` (overlay), about 2 reads per second; TIP-bounded fill for solo intervals, marked `estimate`.
- Outputs: a live feed (JSON lines per match), a final folder per match, and one event table (CSV and HTML). Each number carries its n and source.

### I6. Scheduler and catch-up (inference)

- One process, two queues. **Live** work always goes first. **Backlog** work runs only when live work is idle (no match on the clock), and stops when a match starts.
- If live work falls behind the live edge by more than a limit (first proposal 5 s), the live tracker skips frames to return to the edge. Each skip is logged. The skipped frames do not matter for the final result, because the final pass reads the mirror.
- Backlog jobs: the final pass of each match; matches missed while the inference end or link was down; segments the mirror is still fetching.
- State is on disk (JSON lines). After a restart, the process resumes and adds missed work to the backlog.

## Delay, as measured

`delay = (time the output line is written on the inference end) − (time the frame's bytes were written on the receiver)`. Report median and p95, per stage (transport, decode, detect, solve). On a replay, the frame time comes from `ffmpeg -re` pacing. A live run adds the stream's own delay from Douyu, which we do not control.

## Open (Allen)

- **CNSHQ3/4 field views.** `register_clip_plate` needs the event in a reference's `events` list. The CNSHQ1/2 refs (`fieldA`, `fieldB`, Nov 14–15) may fit if the venue and cameras are the same. Not known until the day.
- **Recorder retype** into this repo: after Dec 13; needed before Guangzhou (Dec 26), where the laptop runs both ends.
