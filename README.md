# beekeeper

Live robot tracking and per-robot statistics for FTC BIOBUZZ matches, from the event livestream.

Official FTC results give only alliance totals. beekeeper watches the broadcast stream while the event runs. It finds each match, tracks the four robots, and gives statistics for each robot, about 2 s behind the stream. A full, exact pass on each match follows after the match ends.

Status (2026-12-09): works end to end on recorded event days. It is not yet tested at a live event. First live use: Shanghai qualifiers (CNSHQ3/4), Dec 12–13, 2026. Current state and open items: [docs/status.md](docs/status.md).

## What it gives

Per match, live and final:

- **Match facts from the stream overlay:** match ID, the four teams, match start (to about ±0.05 s), and the alliance HIVE TIP timeline.
- **Robot tracks:** the field position of each robot, 12.5 times per second, with the team identity from the robot signs.
- **Level 0 statistics per robot:** speed, distance, still time, time in field zones, HIVE visits, AUTO path, contacts. LEAVE and PARK come from FTCScout when it is published, and the tracks are checked against it.
- **Level 1 statistics per alliance:** the TIP timeline, and an estimated fill per TIP interval (marked as an estimate).
- **An event table:** one row per team over the event's matches, as CSV and HTML.

It does not count balls per robot or give shot accuracy. That is research work in progress.

## How it works

There are two ends. They are roles, not machines: run them on two computers or on one.

- **Receiver end:** records the stream into segment files, keeps every byte, and serves the segments over HTTP (read-only).
- **Inference end:** mirrors the segments, reads the overlay, runs the detectors and the tracker, and writes the statistics.

```
stream ─▶ receiver: segments + manifest ─▶ HTTP ─▶ inference: mirror ─▶ overlay reader ─▶ live tracker ─▶ live stats
                                                                                │
                                                     match end ─▶ final pass (full tracker) ─▶ final stats, event table
```

- **Live tracker:** detects robots in every selected frame. Every 2 s it solves the robot paths over the last 30 s of detections, with the identity carried over from the solve before. The solve cost stays constant over the match, so the delay does not grow.
- **Final pass:** at match end, the frozen batch tracker runs on the whole match. Its result is the official output.
- **Nothing is lost:** if the inference end or the link stops, the receiver keeps recording. The inference end catches up from the receiver's copy in spare time.

Design and contracts: [docs/architecture.md](docs/architecture.md). Commands for a test run: [docs/runbook.md](docs/runbook.md).

## The frozen tracker

`src/ftc_stats/` and `data/` are a frozen copy of the research tracker. The weights and package versions are pinned too. The live path calls the same functions, and the final pass gives the same tracks, byte for byte, as the research runs. `tests/test_frozen.py` checks the SHA-256 of every frozen file. See [FROZEN.md](FROZEN.md).

## Install

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on the PATH. Tested on an M1 Pro Mac (inference end) and a Raspberry Pi (receiver end).

```sh
uv sync
```

Then fetch the model files:

```sh
uv run beekeeper weights
```

- `yolo_v3det.pt`, the robot detector, comes from [allen546/beekeeper-robot-detector](https://huggingface.co/allen546/beekeeper-robot-detector) on Hugging Face, pinned to one revision. Set `HF_ENDPOINT` to use a mirror.
- `yolo11n.pt`, the person detector, is downloaded by Ultralytics itself.

Both files are checked against `models/SHA256SUMS`. A file with another hash is deleted and not used.

## Run

Receiver end (standard library only; any Python 3.12+):

```sh
python3 -m beekeeper.receiver.serve --live-dir LIVE --cache-dir CACHE --host HOST --port 18900
```

For tests, `beekeeper.receiver.replay` plays a recorded `.ts` file into a live folder at real time.

Inference end:

```sh
uv run beekeeper live --server http://HOST:18900 --out OUT --event CNHAQ1 --view main \
  --ftcscout FTCSCOUT_EVENT.json
```

Full steps, fault tests and where to read the results: [docs/runbook.md](docs/runbook.md).

## Tests

```sh
uv run pytest           # fast set
uv run pytest -m slow   # real-video golden tests (need the test videos, else they skip)
```

Each stage has unit tests and fault cases that are shown to fail. Golden tests compare against hand-checked runs. Measurements, with their source runs and limits, are in [docs/measurements/](docs/measurements/).

## Results so far

Every number below comes from a file in [docs/measurements/](docs/measurements/) or [docs/status.md](docs/status.md), which also gives the run, the sample and the limits. Most come from one or a few matches, so read them as a direction, not a rate.

- **Overlay reading** (CNHAQ1 Q010–Q013, Hangzhou): match IDs and teams right; match start within 0.05 s of the lab reference (which reads the same clock, so this is not an independent check); TIP counts equal FTCScout.
- **Live tracking delay** (windowed solve, one golden match, CNHAQ1-Q007): from 40 s on, median 2.15 s and p95 3.22 s after the frame reaches the receiver; it does not grow over the match. Full live system on CNHAQ1-Q010 (both ends on one Mac): median 1.79 s, p95 2.88 s from 40 s on.
- **Live identity** (same golden match): from 40 s on, at least 99.9 % of team-labelled live positions per 20 s bin name the same robot as the final tracks.
- **Final result time:** final stats about 140–150 s after match end (one match).
- **LEAVE and PARK from tracks do not match the referees, as expected.** Over 282 tracked matches (13 venues, tracker before the Dec 8 freeze), the tracks agree with the FTCScout referee entries in 77 % of robot-matches for LEAVE, 82 % for AUTO PARK and 71 % for TELEOP PARK (892 robot-matches compared). Most TELEOP PARK errors are parks the tracks miss (247 of 257). Referees judge PARK on the robot's chassis; the tracker has one floor point per robot, not the chassis outline. beekeeper therefore reports FTCScout's values when they exist and shows the disagreement. On the golden match all 12 agreed, so one match was not enough to see this.

## Limits

- Field views and overlay layouts are data per venue. A new venue needs one marked field view.
- Live identity comes from the robot signs. It appears some seconds into a match, and before that robots are labelled by their start positions.
- The first 20–40 s of a match have a longer live delay (about 11 s, then 2–5 s), while the tracker waits for the field registration.
- Tracks-derived LEAVE and PARK use one point per robot, not its chassis, and disagree with the referees in about 1 of 4 cases (above).

## Licence

AGPL-3.0, see [LICENSE](LICENSE). beekeeper uses Ultralytics YOLO, which is AGPL-3.0. The robot detector weights are AGPL-3.0 too.
