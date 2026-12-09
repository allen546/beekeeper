# FTC robot stats: rules for Claude

What the project is, the ideas we keep and the data: the lab repo `~/Desktop/ftc-robot-stats` (README.md, docs/scouting-plan.md). This file holds the standing rules. The rules in `~/.claude/CLAUDE.md` (uv, `direct`, no network configuration, how to ask Allen) also apply.

## How we work

These rules exist because the earlier project failed in long sessions. Errors clustered in sessions of about 600 tool calls with several compactions, where one context planned, ran jobs and debugged at once.

- **One task per session.** Stop at about 150 tool calls, or before a compaction. Commit first.
- **State lives in the repo, not in memory.** At the end of a session, the last commit message says: what is done, what is open, which jobs run and how to check them. Memory holds only Allen's preferences and environment facts, never project numbers or results.
- **Plans start from the goal.** Build each plan from the need and the constraints, not by patching the last plan. Give the cheapest plan that meets the need, and say what more rigor would buy. Measure every untested leg (speed, space, access) for 5 minutes before you commit to it.
- **One live plan.** When a plan changes, edit the plan in place or mark the old one superseded in the same commit.
- **Commit every working step.** Nothing in a scratch folder feeds the dataset or a result. Project files never live in `/tmp` or the Pi home folder.

## Subagents (Allen to confirm)

- I plan and review. Sonnet subagents implement, one task with one done-when, sized to end well under an hour. A separate Haiku or Sonnet subagent verifies the work against the spec and the real outputs. I read their summaries.
- A verifier never accepts the implementer's "all pass". It runs the tests itself and checks outputs on real data.
- If a subagent fails about twice or churns, stop it and solve the problem directly.
- Every brief includes the uv rule and the network rule from `~/.claude/CLAUDE.md`, and the evidence rules below.

## Evidence

- **Every number cites its source:** a file path, a log line or a command. Read the final output (for example the count line of a run log), not a progress line or a grep tally.
- **Caveats travel with the number,** into summaries, commit messages, docs and memory.
- **An estimate is never stored as a plain number.** A value in a data file says how it was obtained and its error, for example `start_method: clock` with `start_err_s`.
- **A stand-in must measure the right thing.** Check that a proxy (allocated disk blocks, a guessed route, a text sort, one failed URL) means what you think before you conclude from it.
- **Anomalies are evidence.** One known exception means you test the method on 3 random cases, not that you add a footnote.
- **Small differences on 2 clips are noise.** Say so.
- **A clip used to choose a change is no longer held-out.** Split train and test by connected groups of shared teams (FTCScout rosters), never by event code.
- **Don't claim a person checked something** unless a transcript or a file shows it.

## Code

- **One way to do each thing:** one match finder, one clip reader, one overlay reader.
- **No silent fallback.** When a stage cannot decide, it writes status `manual` and the reason. It never guesses.
- **Tests that can fail.** Each stage has unit tests, golden tests on real data that a person checked, and fault cases shown to fail. A test that cannot fail for the error it targets is not a test.
- **Layouts and constants are data,** with the frames or measurements that define them.
- **One writer for the store.** Workers write to staging. Only the store's add step writes into the store; it checks SHA-256 and never overwrites different content.
- **A run record for every output:** git commit, command, input checksums, parameters, host, times. Never secrets: cookies and tokens come only as file paths.
- **Old code is a reference, not a source.** Never import from `allen546/ftcscout`. Type a function again, write new tests, and name the old file in the commit message.
- **Small modules:** pure functions on data, about 300 lines or less.

## Safety

- Machine details, store paths and where the secrets live: `CLAUDE.local.md` (not in git). Never print a secret, and never commit a machine address, a token or a cookie.
- Ask Allen for a "go" on a written list before you delete, move or reformat anything.
- Don't start paid compute (AutoDL, AMD Developer Cloud). Allen decides.

## Decisions not to reopen

- Claude-read labels may train the detector (Allen, 2026-11-26; Usage Policy question settled).
- No local vision-language models for per-crop or per-frame work.
- No SAM 2 tracking without new evidence.

## beekeeper only

- This repo is the product: the live path from the stream to tracks and stats. Design and contracts: [docs/architecture.md](docs/architecture.md). The lab repo `~/Desktop/ftc-robot-stats` keeps the research.
- `src/ftc_stats/` is frozen (copied from the lab repo at 78d2c0a; hashes in `FROZEN.md`). Never edit it. A change there needs Allen's go and a new freeze commit.
- The weights in `models/` are frozen (`models/SHA256SUMS`).
- Two ends, named by role: the receiver end (records, keeps and serves the stream) and the inference end (mirror, models, stats). They are different machines. Code, commands, IDs (R1–R2, I1–I7) and docs name the role, never the host (Allen, 2026-12-09). The current hosts are written once, in `docs/architecture.md` "Ends".
