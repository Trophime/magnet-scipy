# Clock alignment: pupitre, dmesg, Cirrus, pigbrother

Exploratory scripts (2026-12-03) behind the "Clocks" section of
[prompts/event_root_cause_classification.md](../../prompts/event_root_cause_classification.md).
They measure the offsets and drifts between the time stamps of the four record
sources, using the power-supply setpoint commands (Cirrus, dmesg) and the
ramps they produce (pupitre currents, pigbrother `Référence_A1–A4`).

| Script | What it measures | Output (`benchmarks/results/clock_alignment/`) |
|---|---|---|
| `ramps.py` | pupitre (1 Hz) vs Cirrus, M9 2026-09-19: A1 ramp starts in `Idcct1` | `pupitre_ramps.csv` |
| `pb_ref.py` | pigbrother Archive and Overview vs Cirrus, M9 2026-09-19: offset and drift per file | `pigbrother_ramps.csv` |
| `survey.py` | pigbrother Overview vs Cirrus, all Cirrus days, M8/M9/M10 (≈ 2.5 min) | `cirrus_commands.csv`, `ramps.csv`, `fits.csv` |
| `dmesg2023.py` | pigbrother Overview vs dmesg uptime, M9 19–20 Sept 2023 (no Cirrus) | `dmesg2023_pairs.csv` |
| `pupitre_survey.py` | pigbrother Overview vs pupitre clock, any period (current ramps `Courant_Ax` ↔ `Idcctx`), e.g. 2024 (≈ 1 min) | `pupitre_fits_<start>_<end>.csv`, `pupitre_pairs_<start>_<end>.csv` |
| `common.py` | paths, pupitre/pigbrother loaders (python_magnetrun), Cirrus CSV reader, setpoint extraction | — |

## Results

- **Cirrus ↔ pupitre:** Cirrus ≈ pupitre time label + 0.5 s (rows are whole
  seconds, sample about 0.5 s into the second); no drift over 3.5 h. One day.
- **Time convention:** pigbrother time is python_magnetrun's
  `wf_start_time + t`, with `t = i·dt + wf_start_offset` (0.5 s for
  Overview, 1/240 s for Archive files). All file-start offsets below are in
  that convention; with bare `i·dt` the Overview offsets read 0.5 s lower
  (and the Overview 0.5 s below the Archive of the same period).
- **pigbrother within a file:** pigbrother time runs fast by
  **0.173 % (+6.23 s/h)**, in every housing, Overview and Archive alike,
  in 2023 (vs dmesg uptime) and 2025–2026 (vs Cirrus).
- **pigbrother file start vs Cirrus:** Overview ≈ +0.5 s (2025-04 → 07),
  ≈ 0.0 s (2025-09 → 2026-06); from mid-2026 the pigbrother wall clock slides
  about −1 s/day with resets (M9 and M10 together).
- **2019–2024 (no Cirrus, `pupitre_survey.py`, vs the pupitre clock;** the
  method reproduces the Cirrus-based offsets within 0.4–0.9 s on M9
  2026-09-19/20; 756 good Overview files, M9 and M10):

  | Period | Within-file drift | File start vs pupitre | Reading |
  |---|---|---|---|
  | 2019 Q2 – 2020 Q3 | 6.09–6.15 s/h (0.170 %) | ≈ +0.5 s (M9 2019: −0.4 s) | slightly slower pigbrother sample clock |
  | 2020 Q1 | 6.09–6.12 s/h | +221 … +222 s, M9 and M10 alike, constant | fixed offset common to both housings (shared pigbrother clock, probably) |
  | 2020 Q4 – 2021 Q4 | 6.23 s/h | +0.6 … +0.9 s | normal |
  | 2022 | 5.5–6.2 s/h | walks and jumps: M10 ≈ −5.5 s/day (May–July) and ≈ −17 s/day (late Sept–Nov), M9 ≈ −1 s/day with jumps up to +155 s | **pupitre clocks** running fast, reset now and then |
  | 2023 – 2024 | 6.23 s/h (2024: M9 IQR 6.228–6.243) | ≈ +0.5 … +0.8 s | normal |

  Telling which clock moved: pigbrother's within-file time comes from its
  sample count, so a pupitre clock running fast lowers the measured
  within-file drift by exactly its daily walk rate (M10 2022: 6.23 − 0.23
  = 6.00 s/h with −5.5 s/day; 6.23 − 0.71 = 5.52 s/h with −17 s/day). A
  pigbrother wall-clock error moves the file start offsets but leaves the
  within-file drift at 6.23 s/h (the mid-2026 slide measured against Cirrus).
- Overview files before late 2021 use the group `Courants et Ref.
  Alimentations` (same channel names; python_magnetrun maps it to
  `Courants_Alimentations`); some 2021 files hold only `Puissances`
  and are skipped. Overview files exist from 2019-05 (M9) and 2020 (M10).
- Correction per pigbrother file:
  `t_true = wf_start_time + t / 1.001732 − a`, with `a` fitted per file.

## Running

pupitre and pigbrother files are loaded with python_magnetrun
(`common.load_pupitre`, `common.load_pigbrother`). Use the magnetdb-duckdb-demo
venv with python_magnetrun on the path (its own `magnetrun-env` is broken) and
run from this directory, so that `common.py` is importable:

```bash
P=~/github/magnetdb-duckdb-demo/.venv/bin/python
export PYTHONPATH=~/github/python_magnetrun
cd benchmarks/clock_alignment
$P ramps.py
$P pb_ref.py
$P survey.py
$P dmesg2023.py
$P pupitre_survey.py --start 2024-01-01 --end 2024-12-31   # ≈ 1 min
$P pupitre_survey.py --start 2019-01-01 --end 2023-12-31   # ≈ 9 min
```

Inputs (paths in `common.py`):

- pupitre and dmesg: `~/LNCMIG-Data/records/srv-data-install/<housing>/`;
- pigbrother: `~/LNCMIG-Data/records/pbsurv/<housing>/{Overview,Fichiers_Archive}/`;
- Cirrus CSV exports (`ramps.py`, `pb_ref.py`):
  magnetdb-duckdb-demo `python_magnetrun/examples/runlogs/cirrus/A1–A4/`
  (2026-04 → 2026-10 only);
- Cirrus raw mirror (`survey.py`): `~/LNCMIG-Data/cirrus-test/cirrus/`, read
  with `rawlog.py` and the session table `out/sessions.csv` from
  magnetdb-duckdb-demo `local_analysis/cirrus_raw_validation/`
  (**git-ignored in that repo**: a local prototype, to be replaced by
  `python_magnetrun.runlogs.pupitre.CirrusRunlogLoader`);
- `dmesg2023.py` uses `parse()` from [../dmesg_reference.py](../dmesg_reference.py).

## Caveats

- `survey.py` can mismatch when a pigbrother reference has many ramps that
  Cirrus does not log as setpoints (M10 2026-07: 117 ramps vs 14 commands gave
  spurious −380 s fits). Trust files where A1/A2 and A3/A4 agree.
- Ramps from 0 A start 4–5 s after the command (converter start-up): skipped.
- Not yet checked: whether Default and Spike files share the pigbrother time
  base; the pupitre ↔ Cirrus 0.5 s on other days.
