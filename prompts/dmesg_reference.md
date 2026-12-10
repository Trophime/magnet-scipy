# Reference currents from the pupitre dmesg files and the Cirrus rectifier logs

Status: dmesg exploration done 2026-11-28; Cirrus section added the same day from the analyses in
magnetdb-duckdb-demo and python_magnetrun (not re-run here). Plan for later discussion. Nothing is in the package.

Motivation: some runs have no pigbrother `Référence_*` channels. C8 240717-174346 is pupitre only, because
pigbrother was off from 2024-07-17 00:08 to 2024-07-18 09:54. Its reference is currently the measured pupitre
current (`examples/M9_M23072801_C8_pupitre_only`). The pupitre `.txt` has no reference column. Can the dmesg files
stored next to the pupitre files supply the reference?

Related: [signal_residual_analysis.md](signal_residual_analysis.md) (segmentation by regime, timing checks),
[archive_deviation_detection.md](archive_deviation_detection.md), [test_campaign_M23072801.md](test_campaign_M23072801.md).

## The files

- Location: `~/LNCMIG-Data/records/srv-data-install/M9/`, about 3400 files named `dmesg<YYYY.MM.DD>.dmesg`, next to
  the pupitre `<date> - <time>.txt` and `<date>.M09.log` files.
- **A file holds the previous day's log** (rotated at midnight). `dmesg2023.09.16.dmesg` starts with
  "Fri Sep 15 00:00:02". For a run on day D, read `dmesg<D+1>`.
- Each file has a `date` line every 5 minutes (288 lines, about 8.6 kB when there is nothing else). On some days it
  also holds the kernel log of the power-supply control driver (PSCR), with lines of the form
  `[<uptime s>] <message>`.
- Non-empty files per year: 2016 23/23, 2017–2022 ≈ 160–260 per year, 2023 60, 2024 73, 2025 174, 2026 125.

### Ramp commands

```
[1155139.446108] PSCR_DAC_RAMP_RATE : 49.999748        rate [A/s]
[1155139.746194] PSCR_DAC_RAMP_REF : 6745.293625       target [A]
[1155140.046142] PSCR_DAC_START - time : 1111200      ms since magnet start (PSCR clock)
```

- `uptime − time/1000` is constant within one magnet session (±0.1 s). Use it to group commands by session and
  to separate several runs on the same day.
- In 2016 the format was `RATE ==========` / `REF ==========` with `CMD_MODE_CMD`.
- Other useful lines:
  - at faults, the reference and measured current per converter:
    `A1 ref = … - dcct = …`, `A3 ref = …`, `PS ERROR`, `PS_GLOBAL_FAULT`, `ERR COILS … à I = …, u = …, dr = …`;
  - start-up sequence: `PSCR_SEQ1/2`, `Démarrage HT/Red Ax`, `Polarité`, `Mode ECO`, `PSCR_STOP`.

## Results

Script: [benchmarks/dmesg_reference.py](../benchmarks/dmesg_reference.py) (exploratory, kept for the records;
outputs in `benchmarks/results/dmesg_reference/`; the C8 comparison was run inline with its `parse()` and `build()`,
adding a fitted time offset and a GR1/command ratio). `parse()` extracts (t, target, rate, uptime, last heartbeat). `build()` creates a piecewise-linear profile:
at each command it ramps from the current value to the target at the given rate, and a new command replaces the
unfinished ramp.

### C7 230919-190811 (dmesg2023.09.20)

There are 4 commands in the session: 5188.7 A, 0, 6745.3 A and 16084.9 A, all at 50 A/s. The run ends with a
converter trip at 1805 s.

- **GR2 (Bitters) follows the command.** It ramps at 49.8–50.0 A/s, and the plateaus are 5188.0 and 6744.0 A.
- **GR1 (insert) = 1.738 × command above 6 kA.** It ramps at 86.6 A/s = 1.732 × 50, with plateaus at 9017 and
  11723 A. The GR1/GR2 ratio is 2.53 below 3 kA and 2.03 at 3–6 kA.
- **The Bitter start is delayed when ramping up from 0.** The insert starts at the command; GR2 starts at full rate
  18–20 s later, after a slow creep. This delay is not logged.
- **Clock offset: the dmesg clock leads the Overview by about 5.4 s.** Sync on the trip: `PS ERROR … time :
  1810609` against the reference drop at t = 1805.29 s in the Overview. The plateau-to-ramp starts give −5.5 s
  (1670 s) and −7.9 s (282 s). The offset can't be fixed from dmesg alone, because the 5-minute timestamps only
  bound it to ±150 s.
- With the 5.4 s offset, outside the two start-up ramps:

  | | Bias [A] | RMSE [A] | Max [A] |
  |---|---|---|---|
  | GR2 = command | −6.8 | 31 | 124 |
  | GR1 = 1.738 × command | −12.4 | 55 | 221 |

  The remainder is ±1–2.5 s of timing scatter at 50–87 A/s.

### C8 240717-174346 (dmesg2024.07.18 and .19)

43 commands in one session. Targets are 9929, 11915 and 14258 A; rates are 2.96, 4.93, 5.91 and 11.83 A/s.

- **GR2 does not follow the command.** It climbs to about 26 kA while the command stays at 14.3 kA or below, and
  GR2/GR1 drifts from 0.41 to 0.93 over the run. RMSE: 6.5 kA.
- **GR1 ≈ 2.26 × command, roughly** (RMSE 1.8 kA). It overshoots late in the run.

**So the rule that turns the single logged command into the GR1 and GR2 references changes from run to run, and
it is not in dmesg.** The pupitre header code differs between the two runs: C7 `M23072801-Imax-14350-14350-0xbf96c75c`,
C8 `M23072801-Imax-14350-14350-14500`. `MAGFILE.conf` at the repo root is an M10 file from 2011 and doesn't apply.

**Update 2026-12-09: C8 rebuilt.** The 2.26 × REF fit above was the wrong model. Each GR is a fixed
**two-segment** linear function of the command, with a knee shared by both GRs at REF ≈ 9550 A. The REF values are
multiples of 397.1675 A (one field step; 3971.675 = 10 steps), so the knee is **step 24**, as on M9 2026 with Cirrus.
Plotting measured current against REF, the 8 cycles fall on a single curve. Script:
[examples/build_dmesg_reference.py](../examples/build_dmesg_reference.py) writes `<tag>_reference_dmesg_GR*.csv` and
`circuits-<tag>-dmesg.json` next to the fallback, which it leaves unchanged.

- Fitted on the run's measured pupitre currents, 6 parameters: knee 9550 A (step 24.05); GR1 2.4738 / 1.0512 × REF
  below / above the knee (982 / 418 A per step); GR2 0.8239 / 4.1985 × REF (327 / 1668 A per step). GR1 at the top
  REF (14258 A) is 28.6 kA, about 2 × Imax 14350.
- Clock: run time = PSCR time − 7.6 s, i.e. the pupitre file starts 7.6 s after `Départ programme`, consistent
  with the 6–7 s stamp delay found with Cirrus in 2026. The fitted offset also absorbs the mean tracking lag,
  so it can't be separated from the lag here.
- **The 5-minute `date` lines don't bound the clock.** On C8, the heartbeat before each command implies offsets from
  −306 to +275 s: kernel lines reach the file up to about 10 min late.
- Measured − reference: GR1 bias −0.3 A, RMSE 33 A, max 120 A; GR2 bias +5 A, RMSE 50 A, max 191 A. The largest
  errors are on each up-ramp from the 8737 A plateau to the knee (about 137 s, 7 times): GR1 +90 A, GR2 −150 A. The
  same interval going down fits within about 10 A, so this up/down asymmetry below the knee is not modelled.
- A `PSCR_DAC_RAMP_RATE` line without REF/START is logged when the ramp crosses the knee (+136.5 s after 8737 →
  12312 commands at 5.914 A/s, i.e. REF = 9544 A).
- Coupled PID run (`coupled_main_refactor`, 0–3000 s) with the dmesg reference: simulated vs measured current
  RMS 27 A (GR1) and 89 A (GR2). With the fallback, the reference was the measured current itself.
- Not yet checked: whether the same knee and slopes hold on the other 2024 runs with dmesg (C5 240725, C6, C7
  240719, C9). If they do, the map could be fixed per period instead of fitted per run. C7 2023 used another table
  (GR2 = REF).

### Coverage of the M23072801 campaign

Only 9 of 24 runs have a non-empty dmesg day: C1 231012, C2 240416, C5 240417 and 240725, C6 240726, C7 230919
and 240719, C8 240717, C9 240804. None of the C0 runs do. Days with runs can be timestamps only (for example C2
240716), so the driver logging is not systematic. A non-empty day is not yet confirmed to contain that run's
commands for all 9.

## Cirrus rectifier logs

Sources, all outside this repo:

- magnetdb-duckdb-demo `plans/`:
  - [NOTES_cirrus_A1_runlogs.md](../../magnetdb-duckdb-demo/plans/NOTES_cirrus_A1_runlogs.md): log format,
    reference rebuilt from the log, gain sets;
  - [NOTES_cirrus_M9_2026-09-19_20.md](../../magnetdb-duckdb-demo/plans/NOTES_cirrus_M9_2026-09-19_20.md):
    A1–A4 together with the M9 dmesg, clock alignment, setpoint scales, the 19:54:40 trip;
  - [NOTES_cirrus_raw_logs_validation.md](../../magnetdb-duckdb-demo/plans/NOTES_cirrus_raw_logs_validation.md):
    raw-log segments, absolute time, vocabulary, sessions, trips;
  - [NOTES_cirrus_A1_experiment_matching.md](../../magnetdb-duckdb-demo/plans/NOTES_cirrus_A1_experiment_matching.md):
    Cirrus session ↔ pupitre experiment;
  - `PLAN_cirrus_mirror.md` (git-ignored).
- python_magnetrun:
  - `requests/cirrus_logs.py`: server CSV download;
  - `requests/cirrus_mirror.py` (`magnetrun cirrus-mirror`): raw logs and XML configs;
  - prototype raw-log reader `rawlog.py` in `magnetdb-duckdb-demo/local_analysis/cirrus_raw_validation/`.
- The dmesg findings above (2023–2024) have been added to the duckdb-demo notes: `NOTES_cirrus_M9_2026-09-19_20.md`
  (section "dmesg on the M23072801 campaign") and `NOTES_cirrus_raw_logs_validation.md` (open question 4).

### What the logs are

- One log per rectifier, feeds A1–A4, written by the Cirrus controller.
- On M9: GR1 = A1 + A2 (started by the PLC), GR2 = A3 + A4 (A3 started by the client, A4 follows A3).
- A feed is shared between housings. The client IP gives the housing: .80 / .90 / .100 = M8 / M9 / M10, with
  parameter sets 18 / 19 / 20.

### What they give, per converter

| Item | Log lines | Use here |
|---|---|---|
| Reference | `nouvelle consigne de X A`, `passage en rampe X A/s`, `stop/start rampe actif`, `marche/arret redresseur fin` | piecewise-linear reference **per converter**. A request of 0 A is held at 5 A while the rectifier runs; below 60 A the ramp is 10 A/s whatever the client asks. Checked on A1 against the logged threshold crossings: within about 1.3 s going up, 1.5–2.5 s lag coming down |
| Gain sets | `Changement de seuil à <I>, nouveau parametre jeu :<j> seuil <k>`, followed by KI/KP/kd and `uk_max` per regulator; XML configs | thresholds 60 / 800 A going up, 780 / 50 A going down (hysteresis). magnet-scipy's PID model uses 60 / 800 A **without** hysteresis, with gains chosen by hand |
| Trips | `arret redresseur en presence de defaut (mesure I : … consigne I : …)`, fault inputs by name (`DFT_DIS020_T3`, `defaut D3`, …) | actuator windows for the residual analysis; measured I at the trip |
| Other | inverter polarity (A3/A4), FPGA frame errors, `mesure n ignorer` | context; some values are anomalous |

### Setpoint scales on M9 (2026-09-19, M9_A260707_00)

The client sends targets in field steps:

| Channel | A per step |
|---|---|
| A1, A2 | 483.527 |
| A3, A4 | 185.971 |
| dmesg `PSCR_DAC_RAMP_REF` (RS485 bus 2) | 421.419 |

- What the `PSCR_DAC` channel drives is unknown; it has no Cirrus counterpart.
- The three are proportional up to step 24. Above step 24, A3/A4 rise about 2.45× faster per step than A1/A2.
- Ramp rates: 57.34 A/s for A1/A2 and 22.05 A/s for A3/A4, i.e. the same step rate.

**This explains the dmesg result above.** `PSCR_DAC_RAMP_REF` is a third channel with its own scale, and the
GR1/GR2 split is non-linear above step 24. That probably also explains C8 (GR2/GR1 drifting from 0.41 to 0.93), but
this has not been checked. On C7 2023, GR2 equalled REF exactly, so the scales were different in 2023.

### Clocks

- Controller `Time` is seconds since boot. Absolute time is fixed once per log segment from the
  `Arret redresseur date <local time>` anchors (spread usually < 5 ms, at most 0.13 s); without anchors, from the
  file mtime (±1 s).
- dmesg ↔ Cirrus: wall time = uptime + a constant, with no drift. `PSCR_DAC_RAMP_REF` matches the A1 setpoint
  within 3 ms. **So Cirrus anchors the dmesg uptime to wall time**, which dmesg alone can't do (its 5-minute
  timestamps only bound it to ±150 s).
- Pupitre experiment start − Cirrus session start: median +6.2 s (range 5.7–22.5 s). Pupitre file names are stamped
  about 7 s after the program start.

### Coverage and pitfalls

- The raw-log copy covers **2025-03-20 → 2026-11-05**: about 593 daily files per feed, 1.8 GB, in
  `~/LNCMIG-Data/cirrus-test/cirrus/A1–A4`. The server CSVs (`python_magnetrun/examples/runlogs/cirrus`) start in
  2026-04 to 2026-06.
- **There is no Cirrus data for the M23072801 campaign (2023-09 → 2024-08)**, so C0–C9 can only use dmesg.
- M9 Archive files exist throughout the Cirrus period (for example 73 in 2025-06 and 51 in 2026-09).
- Pitfalls:
  - the A2–A4 server CSVs still contain repeated downloads, so use the raw logs;
  - the server gives wrong dates (`2014-…`) for segments without an anchor;
  - a reset loop in December 2025 produced daily files of 44–100 MB;
  - a few `mesure n ignorer` values are anomalous.

### Candidate demonstrator: M9 2026-09-19

| Source | Files |
|---|---|
| Assembly | M9_A260707_00 (insert M25032101, Bitters newBi10) |
| pupitre | `2026.09.19 - 14:18:49`, `20:00:32`, `20:04:18` |
| Archive | `M9_Archive_260919-1418`, `-1918`, `-1939`, `-2004` |
| Default / Spikes | `M9_Default_260919-195518_Courants50Hz`, `-200105_DefautNums`, Spikes from 20:06 |
| Cirrus | A1–A4 for 2026-09-19 |
| dmesg | `dmesg2026.09.20` |

Content of the day:

- 1-step ramps up to step 28.8, then 5-step jumps;
- a polarity change of A3/A4 between sessions;
- the **trip at 19:54:40**: `ERR COILS` on coil 7 about 30 ms before `pret 2` drops, with the coils then flagged
  in order of their configured inductance. Is it a real anomaly or an inductive artefact at the start of the ramp?
  This is an open item in the duckdb-demo note, which needs higher-rate data. It is exactly the fast-band question
  of [archive_deviation_detection.md](archive_deviation_detection.md).

Missing: a magnet-scipy configuration for M9_A260707_00 (R tables, inductance matrix, circuits JSON). There is none
in `examples/` yet.

## What dmesg is good for now

1. **Command events**: the time, target and rate of each operator ramp. Useful for regime segmentation (ramp start
   and end, from the command itself instead of a noisy derivative) and for labelling operator actions.
2. **A second clock** for aligning the pupitre, pigbrother and the PSCR. See also the 8.4 s pigbrother/pupitre
   offset found on M9.
3. **Fault context**: the reference and DCCT per converter, coil voltages and ΔR at the trip, at about ms
   resolution.

It is **not** a drop-in replacement for `Référence_GR1/GR2`.

## Steps (for later)

0. **Reference per converter from Cirrus (runs from 2025-03 onward).** Rebuild A1–A4 from the raw logs, including
   the 5 A hold, the 10 A/s ramp below 60 A, and hold/resume. Reuse the python_magnetrun reader (`cirrus_mirror` /
   `rawlog.py`) rather than writing a new parser. Do this at campaign-build time, producing the
   `<tag>_reference_GR*.csv` files, so magnet-scipy stays free of readers. → verify: against the Archive
   `Référence_A1–A4` at 120 Hz on M9 2026-09-19, report bias, RMSE and timing offset per converter, and check
   GR1 = A1 + A2, GR2 = A3 + A4.
0b. **Clock chain on 2026-09-19**: Cirrus anchors → dmesg uptime → pupitre → pigbrother. → verify: one offset per
   source, compared with the 8.4 s pigbrother/pupitre offset found earlier and with the 5.4 s dmesg/Overview
   offset on C7.
1. **Ask the pupitre/PSCR maintainers** what `PSCR_DAC_RAMP_REF` drives (421.419 A/step on bus 2, no Cirrus
   counterpart), what the setpoint scales and split law were in 2023–2024, and what the third field of the `Code:`
   header means. Cirrus answers the split question from 2025 onward, but not for the M23072801 campaign.
   → verify: a written rule that reproduces C7 and C8.
2. **Promote the parser.** There is already a dmesg parser in
   `magnetdb-duckdb-demo/local_analysis/cirrus_M9_2026-09-19_20/dmesg_parse.py` (header and line regexes, D−1 rule).
   Agree on one parser, preferably in python_magnetrun next to the Cirrus reader, rather than keeping two.
   Otherwise, move `benchmarks/dmesg_reference.py` into the package (`experiment_io.read_dmesg_commands`, NumPy
   docstrings, PEP 8), with tests on a small dmesg excerpt: the D−1 rotation, session grouping by `uptime − time`,
   a replaced ramp, and the 2016 `REF ==` format. → verify: the tests pass, and C7 gives the 4 commands above.
3. **Check coverage.** For each of the 9 non-empty runs, confirm that the session's commands are present and that
   `t_max` covers the run. → verify: a table per run (number of commands, span, matched or not).
4. **Offset per run.** Estimate the dmesg-to-Overview offset from a sharp event or by fitting ramp starts. Check
   whether it is constant (5.4 s on C7) or drifts. → verify: offsets for C7 230919 and 240719, C5 and C6.
5. **Done for C8 without step 1 (2026-12-09)**, with the per-run two-segment map fitted on the measured currents
   (see the C8 update above). Original wording: **if step 1 gives the rule**, rebuild GR1 and GR2 for C8 and compare with the measured pupitre currents (the
   tracking error should be a few A on plateaus). Then decide whether C8 can use a dmesg reference instead of the
   measured-current fallback.
6. **Otherwise**: use dmesg only for event segmentation and alignment (items 1–3 of the list above), and keep the
   fallback for C8.

## Decisions needed

1. Is it worth asking for the PSCR semantics (step 1), or is dmesg kept as an event log only? With Cirrus, this
   matters only for runs before 2025-03.
2. Where should the parsers live? Options: `magnet_scipy/experiment_io.py` (package), `benchmarks/` (analysis only),
   or python_magnetrun / the campaign builder (recommended for Cirrus: magnet-scipy reads only the reference CSVs).
3. **New campaign on 2025–2026 data** (for example M9_A260707_00, starting with 2026-09-19), where Cirrus, dmesg,
   pupitre and pigbrother Archive are all available? It needs a magnet-scipy configuration for that assembly.
4. **PID model**: take the gain-set thresholds (with hysteresis) and KI/KP/kd from the Cirrus XML instead of hand
   values? This is a separate change, and it touches the solver path the student project depends on.
