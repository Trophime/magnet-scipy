# Root cause of Default events: power supply, regulation, magnet or sensor

Status: proposed 2026-12-03, not implemented.

Goal: for each pigbrother Default event, tell whether it comes from a power
supply (A1–A4), the regulation, the magnet, or a sensor, using the pupitre
dmesg logs, the Cirrus controller logs, the pigbrother tdms (Default, Spike,
Archive) and the pupitre 1 Hz files. Frames the offline anomaly-detection
goal of magnet-scipy (detect **and isolate**, see
[anomaly_detection_review.md](anomaly_detection_review.md)).

## Starting facts

- **Default files are not incidents.** Only 44/1229 (M9), 12/280 (M8) and
  14/1091 (M10) Default files match a Cirrus trip; the rest (`DefautNums`,
  `PontAzero`, …) are normal stops or other triggers. The file label is not
  the cause: one trip can produce `DefautNums`, `Courants50Hz` or
  `SpikeAimant` files. Source: magnetdb-duckdb-demo
  `plans/NOTES_cirrus_raw_logs_validation.md` §E.
- **Coverage:**
  - Cirrus: 2025-03-20 → 2026-11-05 (raw copy).
  - dmesg: driver messages on about half of the days (2025: 174 of 358
    daily files contain more than the 5-minute headers); `dmesg<D>` holds
    day D−1. See [dmesg_reference.md](dmesg_reference.md).
  - Spike files: from 2024-07-18 (M9, M10). Default types `DefautNums`,
    `PontAzero`, `SpikeAimant`: from 2025; before, only `Courants50Hz` or
    untyped.
  - MagnetDB overview records: M9 from 2019-05-31.

## What each source contributes

| Source | Content | Limits |
|---|---|---|
| Cirrus (A1–A4) | time to the ms; feeds tripped (single, A1+A2, A3+A4, all); first fault input before the trip (`DFT_PH…`, `OVI pont n`, `DFT_SYNC`, `WATCHDOG_HT…`, `DJ_*`, `DFT_I_MAX_PT…`, `defaut_courant_terre`, `perte_couplage_en_marche`, …); setpoint and measured current at the trip; stop requested by the client vs stop on an internal fault; gain-set switches (60/800 A up, 780/50 A down) and runtime parameter changes (`slave_250`); communication errors | from 2025-03-20; 99 trips under local operation without housing; 180 boot-time forced stops to filter |
| dmesg (pupitre) | `ERR COILS` (pupitre coil-voltage monitoring: magnet side); `PS ERROR … PS_FAULT`, `PS_GLOBAL_FAULT` (supply side); ramp command `PSCR_DAC_RAMP_REF/RATE`; polarity; per-converter ref vs DCCT at faults | about half the days; clock ≈ 5.4 s ahead of the Overview, align on Cirrus |
| Default / Spike tdms (4.8 kHz) | currents, references, each voltage tap (`Interne1–7`, `Externe1–2`), converter fault lines (`Numérique_Alimentation`) | Spike from 2024-07; Spike file time stamp ≈ 6.8 s off `wf_start_time` |
| Archive (120 Hz) | taps and currents for any period | no fault lines |
| pupitre (1 Hz) | context: current, flow, temperatures, pump speeds | too slow to order events |

## Clocks (measured 2026-12-03)

Ordering events needs one time axis. Measured on M8, M9 and M10 (scripts in
[benchmarks/clock_alignment/](../benchmarks/clock_alignment/README.md): `ramps.py`, `pb_ref.py`,
`survey.py`, `dmesg2023.py`, `pupitre_survey.py`; outputs in `benchmarks/results/clock_alignment/`):

| Pair | Result | How |
|---|---|---|
| Cirrus ↔ dmesg | wall = dmesg uptime + constant per boot of the pupitre computer, no drift; matches within 3–20 ms | `Connexion CIRUS GR1 OK` ↔ A1 `Nouvelle connection` (NOTES_cirrus_M9_2026-09-19_20) |
| Cirrus ↔ pupitre (1 Hz) | Cirrus ≈ pupitre time label + 0.5 s (rows are whole seconds, sample ≈ 0.5 s into the second); 23 ramps, IQR −0.56…−0.44 s, no drift over 3.5 h | A1 ramp start in `Idcct1` vs Cirrus command, M9 2026-09-19 only |
| pigbrother ↔ Cirrus, within a file | **pigbrother time (`wf_start_time` + `t`) runs fast by 0.173 % = +6.23 s/h**, the same in M8, M9, M10, Overview and Archive. `t` is python_magnetrun's `i·dt + wf_start_offset` (0.5 s for Overview, 1/240 s for Archive files); with it Overview and Archive give the same file-start offset (bare `i·dt` put the Overview 0.5 s below) | `Référence_A1–A4` ramp starts vs Cirrus setpoints, 328 Overview files 2025-03 → 2026-11, typical rms 0.1 s |
| pigbrother ↔ dmesg uptime (2023, no Cirrus) | same +0.171–0.177 %; after correction, residual drift within ±0.07 s/h; uptime → pigbrother constant identical on 19 and 20 Sept 2023 (to 0.1 s) | 75 dmesg commands matched to 191 ramp starts |
| pigbrother ↔ pupitre (2019–2024, no Cirrus) | drift 6.09–6.15 s/h until 2020 Q3, then 6.23 s/h; file start ≈ +0.5 … +0.9 s vs the pupitre clock, except **2020 Q1: +221 s on M9 and M10 alike** (constant) and **2022: pupitre clocks running fast and reset** (M10 −5.5 then −17 s/day, M9 ≈ −1 s/day with jumps up to +155 s; the within-file drift drops by the same rate, 6.00 and 5.52 s/h, which pins the fault on the pupitre side) | current ramps `Courant_Ax` ↔ pupitre `Idcctx`, 756 good Overview files M9/M10; method checked against Cirrus on 2026-09-19/20 (within 0.4–0.9 s) |
| pigbrother file start vs Cirrus | Overview: ≈ +0.5 s (2025-04 → 07), ≈ 0.0 s (2025-09 → 2026-06); **from mid-2026 the pigbrother wall clock slides about −1 s/day, with resets** (M9: −1.4 s on 15 Sept 2026 → −10.4 s on 24 Sept, back to −1.3 s on the 25th; M9 and M10 slide together) | same survey |

Consequences:

- Neither the pigbrother nor the pupitre wall clock can be trusted blindly:
  pigbrother was off by 3.7 min in 2020 Q1 and slides since mid-2026; the
  pupitre clocks walked by up to 17 s/day in 2022. Fit the offsets per file
  against the best reference of the period (Cirrus from 2025-03, dmesg uptime
  where it has commands, otherwise the pupitre ramps, checking for walks).
- Correct pigbrother times per file: t_true = wf_start_time + t/(1.001732) − a
  (`t` = python_magnetrun time column, offsets above in that convention),
  with the start offset a fitted per file (ramps vs Cirrus commands, or vs dmesg
  commands, or vs pupitre ramps when neither exists). Precision about 10 ms with
  the Archive.
- This explains the earlier per-run pupitre ↔ Overview offsets (+2 … +43 s):
  they grow with the time since the Overview file started.
- Matching can fail when the pigbrother reference has many ramps that Cirrus does
  not log as setpoints (e.g. M10 2026-07: 117 ramps vs 14 commands → spurious
  −380 s fits). Use files with consistent A1/A2 and A3/A4 offsets.
- Still to check: Default and Spike files (same time base?), and the
  pupitre ↔ Cirrus 0.5 s on more days.

## Classification: what moved first

**Power supply**
- Cirrus internal fault input on one feed, before anything at the magnet.
- dmesg `PS_FAULT` / `PS_GLOBAL_FAULT`, no `ERR COILS`.
- Waveform: current leaves its reference first; all taps stay consistent
  with R·I + L·dI/dt (the magnet only follows).
- Example: M9 2023-09-19. `A1_Def12` first → GR1 off, insert current free
  decay τ ≈ 0.2 s → mutual coupling raises the Bitter current by 0.9 kA →
  A3/A4 `I_MAX` trip. The second trip is a consequence; the root cause is A1.

**Magnet**
- One tap deviates from R·I + L·dI/dt while the current still follows its
  reference: local (one tap), not global.
- dmesg `ERR COILS`.
- Any converter stop comes after, recorded by Cirrus as requested by the
  client (pupitre), not as an internal fault input.
- Per-tap residuals are 4–20× more sensitive than circuit sums
  ([voltage-tap work](../benchmarks/tap_residuals.py)). Example without trip:
  M9 2024-08-04, `Interne7` +0.10 V step at 19.9 kA.

**Regulation**
- No hardware fault input; a setpoint step, a gain-set switch or a runtime
  parameter change just before.
- Oscillation, or `I_MAX` on a fast setpoint change. Candidate: M9
  2026-09-19, setpoint jumps of 5, 10, 15 then 20 → trip at 19:54:40.

**Sensor**
- One measurement becomes inconsistent with the others, the rest normal.
  Examples: DCCT GR1 frozen at 20 905 A after the 2023-09-19 trip;
  pupitre vs pigbrother current divergence; flowmeter dropouts.

**Ambiguous: earth fault** (`defaut_courant_terre`)
- Insulation fault in the magnet, the busbars or the converter. With taps
  measured against ground, all tap potentials shift together; the tap
  pattern is the only way to place it.

## Limits

- Before 2025-03 there is no Cirrus and dmesg is patchy: only the
  waveforms remain (e.g. the M9Bitters failure, 2023-06-08). Classification
  then relies on tap residuals in Default and Archive files.
- Deciding what came first needs one clock: see **Clocks** above (Cirrus as
  reference; pigbrother corrected for its 0.173 % drift and per-file offset).
- Causes chain: a magnet fault often ends in a supply trip (protection); a
  supply trip can overload the other magnet through the coupling. Only the
  first event identifies the root cause.

## Plan

1. **Event table**, one row per Default file:
   - nearest Cirrus incident within 0–90 s (boot-time forced stops removed):
     first fault input, feeds tripped, setpoint and current, client-requested
     vs internal stop;
   - dmesg lines within ±3 s (`ERR COILS`, `PS_FAULT`, `PS_GLOBAL_FAULT`,
     ramp command);
   - waveform features: time of first deviation of (I − reference) per GR;
     time and tap of the first per-tap residual over threshold; converter
     fault-line transitions;
   - from 2024-07: spikes per tap.

   This is the `power_events` table proposed in the Cirrus notes
   ("link pigbrother Default files but never count them as incidents").
2. **Rules** → class: supply / regulation / magnet / sensor / no incident
   (normal stop or trigger) / ambiguous.
3. **Validation on labelled cases:**

   | Case | Expected class |
   |---|---|
   | M9 2023-09-19 trip | supply (A1) + coupling + sensor (DCCT) |
   | M9 2026-09-19 trip | regulation? |
   | M9 2024-08-04 `Interne7` step | magnet-local, no trip |
   | M9 2024-07-16 (C7) | negative control (65 Default captures, no fault) |
   | **M9Bitters-newBi09 failure, 2026-05-05** (inner coil M9_newBi09 dead) | magnet: the one confirmed magnet failure covered by Cirrus, dmesg and Spike files |
   | **M23072801 removed 2024-08-06** (user: spikes mostly on `Interne6` / `Interne7`, group `TENSIONS_AIMANTS` of the pigbrother files = outer helix pairs H11H12 / H13H14) | magnet, local, progressive: Spike files from 2024-07-18, Default and dmesg, no Cirrus; same period: Default files 0–10/month → 88 in July 2024, insert-loop R +12 % at high speed, `Interne7` −1.34 V spike (2024-07-19) and +0.10 V step (2024-08-04) |

   Not a failure case: M9Bitters on 2023-06-08. Its inner coil M9Bi was only
   retired, its disks reused to make M9_newBi08 (MagnetDB corrected: status
   `retired`, `retired_parts` [M9Bi]); the outer coil M9Be went on.

4. **Spikes per tap** (inner vs outer Bitter, each insert pair), not per file:
   check whether spikes build up on one coil before a failure (no spike
   files exist before 2024-07). Test on newBi09 before 2026-05-05, and on
   M23072801 in July–Aug 2024 (`Interne6`/`Interne7`), together with the
   insert-loop ψ at 2800 rpm on the same days: does the hydraulic rise come
   before, with or after the spikes, and do both appear only above a given
   current? Hypothesis to test: field-induced deformation of the outer
   helices narrowing their cooling channels (R up at high current, local
   heating, spikes).

Start with the newBi09 case (step 3 → 1 on a single event).

## Open questions

- `ERR COILS` (pupitre coil-voltage check, related to the pupitre `DRcoil`
  columns according to the user; no documented thresholds). Empirical, from
  658 261 M9 dmesg lines on 147 days 2016–2026 (u and dr logged since
  2022-09): plain lines (warning) from |dr| ≈ 9, `ERR COILS DEFAULT !`
  (trip) from |dr| ≈ 12 (1 % / 5 % quantiles 11.8 / 13.1), `Recharge OK`
  near 9 (hysteresis); never below ~5–6.5 kA. Units of dr unknown. Coil
  numbers 1–16 = `Ucoil1–16` (1–14 insert, 15–16 Bitters); bursts mostly on
  coils 14, 10, 15, 16, 11, 13. Confirm the thresholds and dr units with the
  pupitre software if possible.
- Housing attribution for Cirrus trips under local operation (99 trips).

## Related

- [anomaly_detection_review.md](anomaly_detection_review.md)
- [dmesg_reference.md](dmesg_reference.md)
- [magnet_hydraulics_indicator_fix.md](magnet_hydraulics_indicator_fix.md)
- magnetdb-duckdb-demo `plans/NOTES_cirrus_raw_logs_validation.md`,
  `plans/NOTES_cirrus_M9_2026-09-19_20.md`
