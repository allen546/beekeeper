# Runbook: live path test runs

Status: written 2026-12-09 from the code and the smoke run 2 logs. Not yet followed end to end in this form. The next clean smoke run tests it; fix this file where it is wrong.

## What runs where

The receiver end and the inference end are different machines (`docs/architecture.md`, "Ends"). Now the receiver is a Raspberry Pi and the inference end is a Mac. The commands below use `$RECEIVER_SSH` (user@host for ssh) and `$RECEIVER_HOST` (its address); set them first.

- **Receiver, replay** (`beekeeper.receiver.replay`): plays a recorded raw `.ts` at real time into a test live folder. It makes the same files and `manifest.jsonl` lines as the Douyu recorder. Use it only for tests.
- **Receiver, server** (`beekeeper.receiver.serve`): serves the live folder over HTTP, read-only. Port 18900 on `$RECEIVER_HOST`.
- **Inference, live** (`beekeeper live`): copies segments to a mirror, reads frames, runs the overlay reader, the tracker and the stats, and runs backlog jobs.
- The receiver runs a plain copy of the code in `/mnt/ftc-store/store/staging/beekeeper_code/` with the system `python3` (3.13, standard library only). The inference end runs the repo with `uv`.

## Rules for every run

- Use a **new empty folder** on the receiver and on the inference end for each run. Old segments in the folder become backlog jobs and give duplicate matches (smoke run 2 did this, see "Known effects").
- Never point the replay at a real live folder or at the raw store. The raw store is read-only input.
- `--segment-s` must be the same on the replay and on `beekeeper live`.
- Start the server before the replay. Start the inference end after the server.
- Detach long receiver processes with `nohup`, so they outlive the SSH session.

## 1. Copy the current code to the receiver

Do this when `src/beekeeper/receiver/`, `mirror.py`, `frames.py` or `batch.py` changed since the last copy.

```sh
cd ~/Desktop/beekeeper
rsync -a --delete --exclude __pycache__ src/beekeeper/ "$RECEIVER_SSH":/mnt/ftc-store/store/staging/beekeeper_code/beekeeper/
```

## 2. Start the server and the replay (receiver)

Set `RUN` to a new name, for example `smoke3`. `SRC` is a raw file; the store is only read.

```sh
ssh "$RECEIVER_SSH"
RUN=smoke3
T=/mnt/ftc-store/store/staging/fieldglass_test_2026-12-08
SRC=/mnt/ftc-store/store/raw/CNHAQ1/2026-11-28/8250980/082505_006.ts
mkdir "$T/$RUN" "$T/${RUN}_cache" "$T/${RUN}_logs"    # fails if the name exists: choose another
cd /mnt/ftc-store/store/staging/beekeeper_code
nohup python3 -m beekeeper.receiver.serve --live-dir "$T/$RUN" --cache-dir "$T/${RUN}_cache" \
  --host "$RECEIVER_HOST" --port 18900 --log "$T/${RUN}_logs/send.jsonl" > "$T/${RUN}_logs/serve.out" 2>&1 &
nohup python3 -m beekeeper.receiver.replay "$SRC" --out "$T/$RUN" --room 8250980 \
  --segment-s 120 --start-s 280 --duration-s 200 > "$T/${RUN}_logs/replay.out" 2>&1 &
```

- Smoke run: 200 s from 280 s (CNHAQ1 Q010), 120 s segments, so one segment switch happens inside the match.
- Full run (status.md, Next 2): start 240 s, duration 1340 s, 600 s segments, Q010 to Q013.
- Check: `cat "$T/${RUN}_logs/serve.out"` prints `serving ... on $RECEIVER_HOST:18900`.

## 3. Start the live process (inference end)

```sh
cd ~/Desktop/beekeeper
OUT=~/Desktop/beekeeper-data/smoke3        # new empty folder
uv run beekeeper live --server "http://$RECEIVER_HOST:18900" --out "$OUT" \
  --event CNHAQ1 --view main --segment-s 120 \
  --ftcscout ~/Desktop/ftc-robot-stats/data/ftcscout_cache/2026/CNHAQ1.json \
  --exit-when-idle-s 25
```

- `--exit-when-idle-s` ends the process when all segments are closed, nothing new arrived for that long and the backlog is empty. Leave it out on an event day.
- On an event day add `--room <id>` to follow one room only.

## 4. Fault steps for the full run

- **Inference kill (covers Q012):** stop `beekeeper live` with Ctrl-C at the Q012 start, wait for the match to end, start the same command again. The span becomes a backlog job.
- **Link cut (60 s during Q011):** stop the server on the receiver (`pkill -f beekeeper.receiver.serve`), wait 60 s, start it again with the same command. Do not change any network setting.

## 5. Where to read the results (inference end, OUT folder)

| File | What it says |
|---|---|
| `run_record.json` | git commit, command, parameters, skips, probe retries, gaps, manual items, errors |
| `journal.jsonl` | scheduler events: jobs, match starts with source `live` or `scan`, covered spans |
| `matches/<id>/match.json` | per match: start (pts, err_s, method), identity, TIPs, status and reason |
| `matches/<id>/snapshot.json` | last live stats snapshot |
| `matches/<id>/lines.jsonl` | live position lines |
| `logs/live.jsonl` | planner and segment messages |
| `event_table.csv`, `event_table.html` | event table |

Check each final match against FTCScout (TIPs, LEAVE/PARK). Take delay numbers from the run files, not from the console.

## 6. Stop and clean up

- Receiver: `pkill -f beekeeper.receiver.replay; pkill -f beekeeper.receiver.serve`. Check with `ps -eo pid,args | grep beekeeper`.
- Test folders stay. Delete them only with Allen's go on a written list.

## Known effects

- **`coarse` start in smoke run 2** (found 2026-12-09): `matches/m1796741390/match.json` has method `coarse`, `err_s` 0.5, source `scan`, pts -115.034 in `224947_001.ts`. Run 2 reused run 1's receiver folder. The planner saw run 1's segment `224947_001.ts` as unread and made a scan job for it (`journal.jsonl` line 1, reason `no live worker read this span`). That segment starts about 115 s into Q010. The scan sees only TELEOP reads and no transition, so the clock state machine has only the `coarse` rule (one read, 1 s wide). This is the correct output for that span. The live match in the same run (`m1796741673`) has method `leave_2:30`, `err_s` 0.05. The cause is the reused folder, not the live path. Run 1's own live match record is not in the inference-end folder, so this does not explain any run 1 claim.
- The same match then exists twice (Q010 from the scan and Q010 from live), because both runs replayed the same raw video.
