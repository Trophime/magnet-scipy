# Deviation detection on 120 Hz Archive data, offline then online

Status: plan drafted 2026-11-28. A first measurement on C0 has been made (below); nothing is in the package.

Extends the "High-rate path" item of [signal_residual_analysis.md](signal_residual_analysis.md) (ROADMAP V4) and
reuses the per-tap prediction of `benchmarks/tap_residuals.py`. Related:
[time_weighted_metrics.md](time_weighted_metrics.md), [parameter_identification.md](parameter_identification.md)
(V5 method C, open loop), [cooling_model.md](cooling_model.md) (M5, conductor temperature).

## Question

So far, the model is compared with the pigbrother Overview files and the pupitre files, both at about 1 Hz.
pigbrother samples at 4800 Hz, downsamples to 120 Hz (Archive), then to 1 Hz (Overview).
The goal is to use the model to detect deviations from the measurements, offline first and then online.

1. Is that doable with the current model?
2. What are the RMSE and bias between the model and the Archive files?

## Data chain

| Source | Rate | Content | Path |
|---|---|---|---|
| ManuelTrig | 4800 Hz | short snapshots | `pbsurv/M9/…` |
| Default / Spikes | 4800 Hz | 90 s / 1 s captures on events | `pbsurv/M9/…` |
| Archive | 120 Hz | `Courant GR1/2`, `Référence_A1–A4`, `Tensions_Aimant` (Interne1–7, Externe1–2), HT at 2 Hz | `pbsurv/M9/Fichiers_Archive/M9_Archive_<YYMMDD-HHMM>.tdms` |
| Overview | 1 Hz | the same channels | `pbsurv/M9/Overview/` |
| pupitre | 1 Hz | currents, voltages, Tin, flows; set points as Rpm; **no reference current** | `srv-data-install/M9/<date> - <time>.txt` |
| pupitre dmesg | events | power-supply control commands (one master REF/RATE channel), coil-check and fault lines at about ms resolution | `srv-data-install/M9/dmesg<D+1>.dmesg`, see [dmesg_reference.md](dmesg_reference.md) |
| Cirrus | events | per-converter (A1–A4) setpoints, ramp rates, gain-set switches with KI/KP/kd, trips with measured I; absolute time to ms from anchors; **2025-03-20 onward only** | `~/LNCMIG-Data/cirrus-test/cirrus/A1–A4`, see [dmesg_reference.md](dmesg_reference.md) |

Archive values are already in A and V, even though the unit is given as "Volts". Each run's Archive file is
listed in `provenance.json` (`archive`, `archive_span_s`).

## First measurement (2026-11-28, C0 runs)

Script: [benchmarks/archive_metrics.py](../benchmarks/archive_metrics.py) (exploratory, kept for the records;
outputs in `benchmarks/results/archive_metrics/`). Runs: 230916-175522,
231017-122455 and 240405-152426, each with its Archive file.

**Prediction per tap k**, on the 120 Hz grid:

$$U_k = R_k(I, T_\text{in})\,I + M[k,H]\,\dot I_H + M[k,B]\,\dot I_B$$

- R: FE tables `R_14Helices.csv` and `R_M9Bitters_18MW.csv`.
- M: magnettools paired matrix `M9_A230801_00_inductances_pairs.csv`.
- I is taken from two sources:
  - (a) the closed-loop LSODA currents from `benchmarks/results/campaign_newL/runs`, interpolated from about 0.08 s steps;
  - (b) the measured Archive currents.
- dI/dt: Savitzky–Golay filter, 31 points (0.25 s), cubic. The raw central difference is pure noise at 120 Hz.
- Regimes come from the reference: ramp when |dI_ref/dt| > 5 A/s, extended by ±10 s; on when both circuits are
  above 1 kA.
- Calibration per channel: r ≈ a + b·U_R + g·U_L, fitted leave-one-out over the three runs (two runs per fit).

| Channel | Raw plateau bias [V] | Calibrated RMSE, plateau / ramp [V] | White noise at 120 Hz [V] |
|---|---|---|---|
| Interne1–6 | +0.3 … +2.8 | 0.05–0.45 / 0.05–0.21 | 0.002–0.036 |
| Interne7 (H13H14) | −6.0 … −10.2 | 0.27–1.0 / 0.24–0.71 | 0.015–0.022 |
| Externe1 (Bi) | −3.3 … −7.9 | 0.52–1.9 / 0.52–0.97 | 0.03–0.05 |
| Externe2 (Be) | −0.8 … −1.4 | 0.15–0.62 / 0.16–0.31 | 0.017–0.032 |
| H (Σ insert taps) | −2.0 … −2.6 | 0.74–1.5 / 0.71–0.84 | 0.08–0.13 |
| B (Σ Bitter taps) | −4.1 … −9.2 | 0.64–2.5 / 0.65–1.24 | 0.05–0.08 |

Findings:

1. **The raw bias is the FE R-table error.** Interne7 matches the known −14 % on H13H14. Predictions (a) and (b)
   differ by less than 0.2 V, so current tracking and the ODE solver are not the problem: the R(I, Tin) model is.
2. **RMSE at 120 Hz equals the RMSE of 1 s block means, within 1 %.** The model error is slow and deterministic.
   With this model, 120 Hz data adds nothing for slow deviations.
3. **The model error is 10–100× the sensor noise.** Slow-band detection is model-limited, not noise-limited.
4. **The calibrated plateau bias changes from run to run.** Externe1: −0.66 / +0.26 / +1.13 V; B: −0.84 / +0.26 /
   +1.60 V. The likely cause is a missing state (conductor temperature, which depends on flow and power, not only
   Tin), not noise. A fixed calibration therefore can't separate a fault from an ordinary run-to-run change at the
   volt level.
5. **The inductance scale g is not stable across runs.** Interne1 ranges from −0.32 to −1.42, so the inductive term
   on the taps is not identified at C0 ramp rates. Compare the 50–90 µH extra per inner tap in
   [tap_residuals.py](../benchmarks/tap_residuals.py).
6. **The voltage-vs-current lag is 33–258 ms** (best shift), but it changes the RMSE by less than 1 % at the present
   error level. It will matter once the slow error approaches the noise.

Answer to the question: **partly doable.**

- Fast events (under about 1 s): the residual is noise-limited at 2–50 mV per tap. Archive data is worth using here.
- Slow deviations: the residual is model-limited at about 0.1–2 V. Improving it requires a better R(T) model or
  online parameter tracking.

## Method

### Residual generator: algebraic first, observer later

Do **not** use the free-running closed-loop ODE as the detector. In closed loop, the PID makes the simulated
current follow the reference whatever the plant does, and it has no voltage limit (Decision 1 in
signal_residual_analysis.md).

| Option | Form | Causal / online | Notes |
|---|---|---|---|
| **A** (v1) | U_pred from the measured I (above) | yes; causal derivative adds about 0.1 s of delay | same residual as the closed-loop sim on C0; runs in µs per sample |
| B | open loop: the ODE driven by the measured U, residual on I (V5 method C) | yes | stable RL, so the memory is only L/R (τ_H ≈ 0.2 s, τ_B ≈ 1.2 s); needs the voltage-tap sum ↔ converter voltage mapping |
| C | Kalman filter or observer on the coupled RL model, with R as a slowly varying state | yes | gives innovations with a known covariance (white under H0), and tracks R online |

### Two frequency bands

| Band | Content | Limit | Detector |
|---|---|---|---|
| Fast (> about 1 Hz) | trips, steps, coupling transients, spikes | sensor noise, 2–50 mV per tap | high-pass residual (or a causal rolling-median detrend), then CUSUM or GLR for steps, k·σ for impulses |
| Slow (< about 0.1 Hz) | ΔR, thermal drift, offsets | model error, 0.1–2 V | track a and b (offset, R scale) by recursive least squares with forgetting, or as a Kalman filter state; alarm on parameter drift versus the C0 baseline, not on the raw residual |

The fast band needs correct L, M and channel lag, but not the absolute R. The slow band needs a conductor
temperature state. A cheap option is a first-order thermal model per element driven by P = R·I² and the flow; the
complete one is M5 tier 1, fed back into R.

### Event logs (Cirrus, dmesg) as detector inputs

The rectifier controller (Cirrus) and the power-supply control program (dmesg) log what was commanded and when.
The detector should use them as known inputs rather than detect them:

- **Regimes from commands**: ramp start and end come from the setpoint and rate lines, not from a noisy dI/dt.
  This replaces the reference-based ramp mask above.
- **Per-converter reference** (Cirrus) for the PID / closed-loop comparison, and the gain-set switch times
  (60 / 800 A up, 780 / 50 A down) to segment by PID region.
- **Known actuator events** (start/stop, trips, polarity change, fault inputs) mask the residual. They become
  `actuator` labels instead of alarms, as in Decision 1 of signal_residual_analysis.md.
- **Coil-check lines** (`ERR COILS … u = … dr = …`) from the pupitre give the operational interlock's own view at
  about ms resolution. Compare them with the fast-band detector: which fires first, and on which tap?
- **Clocks**: Cirrus anchors give absolute time to about ms and pin the dmesg uptime. This is needed before
  interpreting any window shorter than 2 s.

Online, Cirrus and dmesg would have to be streamed as well, not read from daily files.

### Online constraints

- Causal filters only. The SG filter and the rolling median used offline are centred, so a causal version is needed.
- Calibration fitted beforehand on baseline runs (C0), never on the run being monitored.
- Tin: the pupitre value, raw, at 1 Hz with about ±1 s lag. The offline taut-string reconstruction is not causal.
- Latency budget: one 120 Hz sample = 8.3 ms; option A costs microseconds per sample.

## Steps

1. **Promote the measurement script.** Turn `benchmarks/archive_metrics.py` into `benchmarks/archive_residuals.py`, reusing
   `ElementResistance`, `circuit_coupling` and `TAPS` from `tap_residuals.py`. Add `--runs-dir`, `--groups` and a
   CSV output. → verify: it reproduces the C0 table above.
2. **Check the decimation chain.** Is 4800 → 120 Hz a filtered decimation, a block mean, or plain sample picking?
   600 Hz (12-pulse ripple) is exactly 5 × 120 Hz. Without filtering, it folds back to near DC as a slowly drifting
   offset; 300 Hz folds to 60 Hz. Compare one ManuelTrig snapshot with the simultaneous Archive samples, and do the
   same for Archive → Overview (1 s mean or pick?). → verify: a recorded statement per stage, with the RMS
   difference.
3. **Channel lag.** Estimate the U-vs-I lag from ManuelTrig (4.8 kHz) or from sharp events (the C7 trip), not from
   ramps, where ΔL and skew are collinear. → verify: a lag per channel with its uncertainty, stable across runs.
4. **Campaign statistics at 120 Hz.** Run step 1 on C0–C9. Report per channel and regime: bias, RMSE, white noise,
   the detrended residual spread, and empirical thresholds at a fixed false-alarm rate (the quantile approach of
   `tap_residuals.py`). → verify: the C0 numbers are unchanged; the thresholds are stored as CSV.
5. **Fast-band detector, offline.** Causal high-pass followed by CUSUM/GLR, on these demonstrators:
   - C7 230919, the converter trip and the frozen DCCT: expected to be flagged within 1–2 samples;
   - C7 240716, the negative control: expected no flag;
   - C9 240804, the Interne7 +0.10 V step at t ≈ 8350 s and the spikes: the step is expected to be flagged; the
     spikes are ms-long, so record whether 120 Hz sees them at all.

   → verify: tests on synthetic signals first (step, impulse, frozen sensor, pure noise with no alarm over 10⁶
   samples), then the demonstrator outcomes.
6. **Slow-band tracking.** RLS (or a Kalman filter) on a and b per tap, starting from the C0 calibration. → verify:
   on C0–C6, the run-to-run drift of b stays within a band; quantify the smallest detectable ΔR/R per tap at a
   given false-alarm rate. If the band is too wide, take a thermal state from M5 first.
7. **Online prototype.** Replay an Archive file sample by sample through the causal pipeline (option A plus steps
   5–6). Report latency and alarms. → verify: the alarms are identical to the offline causal run; time per sample
   is ≪ 8.3 ms.
8. **2026 demonstrator: M9 2026-09-19** (M9_A260707_00). It is the only kind of day where Archive, Default/Spikes,
   Cirrus A1–A4, dmesg and pupitre are all available. Target: the 19:54:40 trip, where `ERR COILS` coil 7 fires
   30 ms before the converters drop. Is it a real coil anomaly or an inductive artefact at the ramp start? Needs a
   magnet-scipy configuration for that assembly, and the Cirrus reference (step 0 of dmesg_reference.md).
   → verify: the fast-band residual on Interne7 against the Archive and Default data, ordered in time against the
   Cirrus and dmesg events.
9. **(Optional) Observer, option C.** A Kalman filter on the coupled RL model with R states, if A plus RLS leaves
   structured innovations.

## Decisions needed

1. **Detection target**: fast events only (feasible now), or slow ΔR drift too (needs step 6, and probably M5)?
2. **Thresholds**: per-run σ, or a fixed C0 baseline? (Same question as Decision 2 in signal_residual_analysis.md.)
3. **Online deployment**: where would it run (pigbrother host, pupitre, or a separate machine reading a stream)?
   This decides the interface: TDMS polling, a socket, or something else.
4. **Channels**: the 9 taps and 2 circuit sums only, or also the converter voltages (`Tension A1–A4`) and the bridge
   currents (`Courants_ponts`) for actuator faults?
5. **Campaign**: keep M23072801 (2023–2024, no Cirrus), or add a 2025–2026 campaign where the event logs are
   complete? See Decision 3 in dmesg_reference.md.

## Caveats

- Only three C0 runs so far, so each leave-one-out fit used two runs.
- The closed-loop currents were saved every 0.08 s and the simulated voltage only on the 1 Hz grid. A closed-loop
  comparison at 120 Hz would need `t_eval` at 120 Hz.
- The ramp mask comes from the reference. Thresholding the 120 Hz dI/dt labels everything as ramp.
