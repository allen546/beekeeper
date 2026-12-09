# Windowed rolling solve (2026-12-09)

## Problem

Smoke run 3 (local, CNHAQ1-Q010, commit c7d65fe; `docs/status.md`): the live delay grew through the match, median 1.31 s at match time 40–60 s and 5.36 s at 140–160 s. Cause, from `lines.jsonl` of that run: frame to detection stayed about 0.2 s; each rolling solve ran the frozen chain on all detections since match start, so one solve took 0.57 s at the start and 3.29 s at the end (MILP 2.83 s of the last). A line waits for the next solve and its run, so delay ≈ 2 × solve time. Allen (2026-12-09): fix it now.

## Change

`src/beekeeper/live_window.py`, wired in `live_track.py` (`LiveConfig.window_s`, default 30 s). Same frozen functions on the last 30 s only. Seeds: the latest sample 30–40 s back where each robot of the previous solve has a `det` row whose box equals exactly one cleaned `ok` detection. Identity: alliance side passed in; each path named by its seed's team (`relabels` counts paths the solver had put on the partner's seed); a "team" identity stays. Rows before the seed time are the previous solve's. No window → full solve, reason in the solve record. The final pass is unchanged (full frozen tracker).

## Tests

- `tests/test_live_window.py`, 8 tests on recorded CNHAQ2-Q007 detections (no models, no signs). Mutations, each run once: relabel removed → `test_identity_follows_previous_solve` fails; sticky identity removed → `test_team_identity_is_sticky` fails; prefix cut 1 s early → `test_prefix_is_previous_rows_and_window_reaches_now` fails. Restored: 8 passed.
- `tests/live/test_golden_full.py::test_windowed_run_quality_and_delay_does_not_grow` (identity and distance bar of the full-solve test, plus 140–160 s delay median ≤ 40–60 s median + 0.5 s) passes; `test_delay_growth_bar_fails_on_full_solve_run` shows the old run fails that bar.
- Suites after the change: default 371 passed, 1 skipped, 40 deselected; `-m slow` 40 passed.

## Offline check without signs

`scripts/window_eval.py` on golden CNHAQ1-Q007 detections (`~/Desktop/beekeeper-data/window_eval_q007_w30.json`), anchors off in both runs: solve time in the last 20 s 0.19–0.26 s windowed vs 0.97–1.05 s full; nearest-final-robot distance p95 1.05 in windowed vs 0.36 in full; alliance right 99.6 % in both. Identity cannot be judged without signs (the full run names the right partner 46 %, chance).

## Live golden run (with signs)

Same clip and settings as `run_plate` (2026-12-08): `uv run python scripts/live_golden_run.py --out $DATA/live_track/run_plate_window30 --reg plate --window-s 30`; scored with `scripts/score_live_run.py`. One run each.

| | Full solve, `run_plate` (12-08) | Windowed 30 s, `run_plate_window30` (12-09) |
|---|---|---|
| Solve time, last 5 solves | 1.53–2.02 s | 0.22–0.31 s |
| Steady delay (t ≥ 40 s), median / p95 | 3.24 / 4.57 s | 2.15 / 3.22 s |
| Delay median by bin 40–60 → 140–160 s | 2.87 → 3.85 s | 2.51 → 1.90 s |
| Same identity as final, worst bin from 40 s | 0.985 | 0.999 |
| Median distance to final, worst bin from 40 s | 0.22 in | 0.22 in |
| Solves | 81 full | 62 window, 19 full (first 38 s) |

Relabels: 16 (8 solves, t_in 113–145 s); identity still agreed with the final tracks in ≥ 99.9 % of positions per bin, so carrying identity over was right in those windows. Not measured: what the solver's own choice would have given there.

## Not changed

Early-match delay: median 15.6 s (full) and 14.1 s (windowed) in 0–20 s; 6.3 s and 4.8 s in 20–40 s. It comes from waiting for the registration (known plate wait, `docs/status.md`), not from the solve.

## Limits

One clip for the live comparison, one run each. Window length 30 s was not tuned. A long hidden stretch over the seed search range gives full solves (recorded), and the cost of those is the old cost.
