# Live tracker (M4) on the golden clip, 2026-12-08

One clip (CNHAQ1-Q007, red 16093,21981, blue 23845,36911; batch outputs `~/Desktop/fieldglass-data/golden/new_CNHAQ1-Q007/`), one run per row. Small differences on one clip are noise. Code: `src/fieldglass/live_*.py`. Runs: `scripts/live_golden_run.py`, run folders in `~/Desktop/fieldglass-data/live_track/` (`run_golden_reg`, `run_plate`, `run_plate_shed`; logs `*.log`). Tests: `tests/live/` (22 passed, `uv run pytest tests/live -q`); full `uv run pytest -q`: 373 passed, 1 skipped, 189.7 s (`pytest_full.log`).

Setup: the golden mp4 stream-copied to `golden.ts` (`ffmpeg -c copy -f mpegts`; the container adds +1.4 s to every PTS, match start 8.694 becomes 10.094). A grower thread writes it as a growing file paced by the video packets' DTS (real time); `FrameSource` follows it; the teams arrive 6 s after match start (simulated overlay reader); before that, lines say `identity: seed`. Machine: M1 Pro 16 GB, mps. During the runs `ps` showed only the run itself plus the usual background (sysmond about 50 % of one core, WindowServer, a CrossOver Steam helper at 14 %); no other heavy job. Load average was 18-25 during a run (the run itself).

## 1. Equality with the frozen batch

| Check | Result | Source |
| --- | --- | --- |
| Live robot detections vs batch `det.json` (boxes, tags, conf, fx, fy, wr, hr; `elapsed_s` ignored; pts shifted by 1.4 s) | equal, 1616 of 1616 samples | `run_golden_reg/det.json`, `test_golden_full.py` |
| Live person detections vs batch `people.json` | equal, 1616 of 1616 samples | same |
| Final pass tracks vs batch `tracks.json` | byte for byte identical; `tracks_solver.json`, `field.json`, `analytics.json` also identical (`cmp`) | `run_golden_reg/final/` |
| Final pass reused live detections and people | yes (`final_pass.json`), 47.2 s instead of the batch 210.7 s (summary.json total) | `run_golden_reg/final_pass.json` |

Conditions and caveats:
- This run used the batch's own registration (`field.json`, route a) so the masks and H are equal. With the live plate (route b) the H differs a little (section 2), so detections are not identical (0 of 1616 samples identical: fx, fy differ by 0.1 in or more). `final_pass` therefore checks `same_registration` and, if it differs, calls `run_match` as is. It reuses the live detections only when H, camera, band and lens are equal.
- Batch size: batches of 2 to 4 frames give the same boxes as the batch's 16 (bs 2 and 4 tested on 40 frames; the whole-clip run used batches of 2 to 4). A batch of 1 frame changed 2 of 48 person samples by 0.1 px or 0.001 conf (mps numerics). So the live loop always runs batches of at least 2 frames; this is a measured property of this clip and this torch build, not a proof.
- The batch run that made the golden files had `match_id` empty; `final_pass` is called with the same.
- Fault cases shown to fail: no field mask, one box moved 0.1 px, a shifted H (`test_live_detect.py`), a 0.01 in change in a track (`test_golden_full.py::test_byte_equality_can_fail`), a one-box change in the 1616-sample file.

## 2. Registration

Route b: plate = median of 40 frames, one per 0.5 s, from 8 s before to 12 s after match start, then frozen `locate_band`, `fill_band`, `register_clip_plate`. Compared with the batch H (whole-match keyframe plate), `corner_error` at the 4 field corners (`run_plate/reg.json`):

| Corner (field +-72 in) | pixel error | inch error |
| --- | --- | --- |
| 1 | 0.42 | 0.08 |
| 2 | 6.87 | 0.42 |
| 3 | 0.35 | 0.11 |
| 4 | 0.39 | 0.20 |

Field centre: 0.08 in. Pixel error is large only at the far corner (small scale there). Route a (a given last good registration) passes the frozen geometry check and is used as is; a bad one gives status `manual` (tests `test_live_reg.py`, `test_manual_status.py`: no tracks, one status line). Route b has to wait for plate frames, so positions of the first 12 s of the match are written late (table in section 4).

## 3. Provisional vs final (final = batch `tracks.json`)

`run_plate` (route b, no shedding). Identity of a position = the final robot nearest to it at the same time; "same identity" = it is the labelled team. A robot is labelled by team only when a tracklet on its path has a decisive sign read (team_ll at least the frozen accept margin 3); until then its lines say `identity: seed` and a seed name S1..S4 (left to right). Before this rule, a first version labelled teams without sign evidence and got 21 % same identity at 0-20 s; that version is replaced.

| Match time (s) | team-labelled lines | same identity | median / p95 position difference (in) | seed-labelled lines | seed: median / p95 to nearest final robot (in) |
| --- | --- | --- | --- | --- | --- |
| 0-20 | 86 | 1.00 | 0.14 / 0.22 | 714 | 0.17 / 0.36 |
| 20-40 | 265 | 1.00 | 0.22 / 2.67 | 535 | 0.22 / 0.36 |
| 40-60 | 530 | 0.98 | 0.14 / 8.21 | 270 | 0.22 / 2.38 |
| 60-80 | 800 | 1.00 | 0.14 / 0.54 | 0 | |
| 80-100 | 800 | 1.00 | 0.14 / 0.36 | 0 | |
| 100-120 | 800 | 1.00 | 0.14 / 0.38 | 0 | |
| 120-140 | 800 | 1.00 | 0.14 / 0.28 | 0 | |
| 140-160 | 800 | 1.00 | 0.14 / 0.31 | 0 | |

Per robot over the match: same identity 1.000 (16093), 1.000 (21981), 0.999 (23845), 0.993 (36911); median difference 0.10-0.28 in. Median 0.14 in is the effect of the slightly different H (section 2), not a tracking error (with the batch H, `run_golden_reg`, the median is 0.0 in). The 40-60 s p95 of 8.2 in and the 0.98 are a few lines where a later solve changed a robot that an earlier solve had already written; written lines are never corrected (open item). Team labels appear after about 40 s here (seed tracklets of static robots at the start are hard to read). One clip: no claim for other matches.

## 4. Delay per position line

Delay = wall time the line is written minus wall time the file held the frame's own packet (ffprobe packet end offset, grower log). Median / p95 in seconds; parts: decode (frame yielded by `FrameSource`; includes the file-follow lag measured in `tests/test_frames.py`), detect (batching, waiting for the plate, detection), wait (until the next solve starts), solve (whole chain; signs are read in the background and are not in it).

| Run | Lines | total | decode | detect | wait | solve |
| --- | --- | --- | --- | --- | --- | --- |
| a: route a (batch H), all, no shedding | 6454 | 2.37 / 3.47 | 0.59 / 0.70 | 0.18 / 0.41 | 0.80 / 1.75 | 0.83 / 1.16 |
| b: route b, match t < 12 s | 520 | 16.90 / 20.16 | 0.56 / 0.61 | 15.83 / 18.05 | 0.50 / 1.16 | 0.03 / 0.79 |
| b: route b, 12-40 s | 1120 | 8.17 / 14.84 | 0.59 / 0.64 | 7.10 / 13.77 | 0.44 / 1.21 | 0.12 / 1.04 |
| b: route b, t >= 40 s | 4824 | 3.25 / 4.57 | 0.59 / 0.68 | 0.22 / 1.00 | 0.92 / 1.76 | 1.45 / 2.09 |
| b + shed, t >= 40 s | 4824 | 2.52 / 3.47 | 0.59 / 0.76 | 0.16 / 0.34 | 0.80 / 1.76 | 0.91 / 1.12 |

Reading: with the registration known (route a), every line is written 2.4 s (median) after its packet, p95 3.5 s. That is "tracking compute (detect 0.18 + solve 0.83) + about 2 s" (decode 0.6 s and the 2 s solve interval are the rest). With route b the first 12 s of the match wait for the plate (detections of those frames queue, then catch up in a burst), so lines of the first 40 s have a median of 8 to 17 s. The first solve is only at match t = 1 s. The solve interval K = 2 s gives a wait of 0 to 2 s (median 0.8 s). No tuning of K was done.

## 5. Real-time factor and load shedding

Busy seconds per stream second (stream 168.9 s). Detect = robot + person detection in the main thread; solve = rolling solve thread; signs = background OCR thread. Sum of the three; process CPU seconds per stream second (`time.process_time`, all threads incl. ffmpeg parent threads, not the ffmpeg child).

| Run | detect | solve | signs | sum | CPU s / stream s | wall s |
| --- | --- | --- | --- | --- | --- | --- |
| route b, no shedding (`run_plate`) | 0.69 | 0.53 | 0.73 | 1.96 | 3.03 | 174.3 |
| route a, no shedding (`run_golden_reg`) | 0.57 | 0.35 | 0.48 | 1.41 | 2.58 | 171.4 |
| route b, shed (`run_plate_shed`) | 0.50 | 0.35 | 0.33 | 1.18 | 2.00 | 171.1 |

Earlier runs of the same code before the label rule (folders `run_plate_a1`, `run_plate_b`) gave a sum of 1.33 and 1.58, so run-to-run spread is about +-0.3. The sum is above 0.85 in every run, but the three parts run on separate threads (mps, two CPU threads) and every run kept up with the stream (wall 171 to 174 s for 168.9 s of stream; detection never fell behind after the catch-up). Each part alone is below 0.85 only in the shed run (0.50 / 0.35 / 0.33) and in route a; unshed route b has signs at 0.73.

What the live path sheds (default `LiveConfig`, the final pass stays full):
- person detection on every 2nd frame (`people_every = 2`); `apply_hidden` then sees person boxes on half the frames;
- signs: tracklets under 30 observations are not read live (frozen default 15); a tracklet that grows keeps its earlier read and is refreshed in the background unless the read is already decisive (8 nats); the OCR runs in its own thread and the solve never waits for it; reads are cached by tracklet content and by crop pixels (OCR calls 462 for 18465 tracklet lookups in the shed run).
- No frame is dropped, no detection is skipped.

Shed run vs unshed (route b): same-identity and position numbers equal within rounding (per robot same identity 1.000 / 1.000 / 0.999 / 1.000, median 0.10-0.28 in); steady delay 2.52 vs 3.25 s median. One clip, one run each: the effect on identity is not shown to be zero. Not shed further: with the sum still at 1.18 a second step would be the solve interval (K = 4 s, +2 s wait) or detection at 6.25 fps; not tried. The overlay reader (M3) CPU was not measured here; the shed run used 2.0 cores on average (M1 Pro, 8 performance + 2 efficiency cores). Memory: crops for the sign reader 300 MB (0.3 MB per frame x 1616 frames), plus up to 160 queued frames (450 MB) until the plate route registers.

## Open

- Written lines are never corrected: later solves that change identity or position of an earlier line only change the next lines. A "revision" line type would fix the 40-60 s p95.
- Route b delays the first 40 s; route a (last good registration of the same view) removes it. Not tried: a shorter plate window (8 s before, 12 s after is a first choice, tuned on nothing).
- The live registration was compared on one clip. Whether the "last good" H stays valid when the camera moves is not checked (the caller must give the same room and view).
- Signs live read from stored crops instead of decoding the mirror segment; `tests/live/test_live_signs.py` shows the result equals `anchor_tracklets` on the real file for the first 25 s (same anchors) and that wrong crops change it. The final pass decodes the file with the frozen function.
