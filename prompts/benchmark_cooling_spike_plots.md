# Benchmark cases: Tout, flow params and event plots

Status: plan, not implemented. Drafted 2026-11-19.

## Request

For each campaign benchmark case (`benchmarks/results/campaign`, C0–C9):

1. Tout estimated from the simulation vs Tout measured.
2. Water flow params fit vs the measured hydraulics.
3. Cases with Spike/Default events: can the prediction/measurement comparison detect spikes?

## Findings before planning

### Tout

- `examples/M9_M23072801/benchmark/build_summary.py` already estimates it on the base case (0–1100 s). Per magnet,
  `estimate_temperature_elevation(P, Q, Tin, BP, HP)` (python_magnetcooling) gives the calorimetric outlet, and
  `mixing_temp` mixes the two magnets. The measured `Tout` follows it with a lag L, a gain k and a low-pass τ
  (memory: L ≈ 40 s, k ≈ 0.90).
- Campaign directories have `Tin_GR*.csv` and `hydraulics_GR*.csv` (flow, hp, bp, rpm), but no Tout. The pupitre
  file (`provenance.json` → `pupitre`) has `Tout`, `Tin1`, `Tin2`.
- The time base needs care: the pigbrother CSV time t equals the pupitre time t plus 8.4 s.

### Flow params

`magnet_scipy.viewer` already has `flow_model(params, I)`, `load_hydraulics` and `flowcheck`, which plot the model
against current for all runs. Missing: a per-case time series showing measured vs model over the run.

### Spikes: tested on C9 (936 Spike captures on the insert)

Score = max |x − rolling median| in ±2 s around each capture time (file-name time, 1 s resolution), against 2000
random windows away from spikes:

| Signal | AUC |
|---|---|
| Archive 120 Hz, insert voltage | 0.29 |
| Overview 1 Hz, insert voltage | 0.61 |
| Residual: measured − LSODA, insert voltage | 0.50 |

The C9 spikes last a few ms (1.5–3.3 V on `Interne7`). A 1 Hz residual averages them out, and 120 Hz sampling every
8.3 ms rarely hits one. The residual is at chance, so the model comparison cannot detect ms spikes from the
overview signals. The 0.61 on the raw overview is probably a confound: spikes occur at particular operating points.
This has not been checked with a baseline matched on current.

The residual does detect trips and sensor faults. C7_230919 (trip with a frozen DCCT) has an insert current
residual of 2.58 kA.

### Event times (found 2026-11-19)

A pigbrother capture file is named after the time it was written, i.e. the **end** of the capture. The TDMS
`wf_start_time` and length give the actual interval:

| Kind | Length | Name time vs `wf_start_time` |
|---|---|---|
| Default | 90 s | about +87 s |
| Spike | 1 s | about +0.85 s |

For C7_230919, the trip at about 1805 s lies inside the first Default capture, [1728, 1818] s. The name time,
1815 s, is 10 s after the trip.

`plot_campaign_cooling.py` reads the intervals from the TDMS metadata. The viewer's `load_events` still uses the
name time, so its Default lines sit at the end of the capture (follow-up).

## Plan

0. **Builder** → verify: CSVs written for the 23 runs, values equal to the pupitre.
   `build_M23072801_campaign.py` writes `<tag>_pupitre_temperatures.csv` (time, Tin1, Tin2, Tout, on the run time
   base), so the plots do not need the data mount.
1. **Tout per case** → verify: the base case reproduces `build_summary.py`'s numbers.
   `benchmarks/plot_campaign_cooling.py`:
   - calorimetric Tout from the simulated U·I (LSODA, rtol 1e-6) and from the measured U·I, with the measured flow,
     Tin, BP and HP;
   - two figures per case: raw (the estimates and the measurement, no lag), and fit (per-case L, k, τ in the title).

   Table: no-lag RMSE, plateau offset, and the fitted L, k, τ with their RMSE.
2. **Flow params per case** → verify: RMS equal to `flowcheck`.
   Same script. Figure per case: rpm, flow, HP, BP measured vs `flow_model(params, I(t))` over time, with the mode
   shaded.
3. **Events** → verify: the C7_230919 trip stands out; the C9 AUC above is reproduced.
   - Figure per case with Default/Spike events: current and voltage residuals (1 Hz), plus the 120 Hz Archive where
     available, with event lines.
   - Table per case: AUC of the residual at Spike and at Default times, against a baseline matched on current.

## Decisions (2026-11-19)

- **Tout:** two figures per case.
  - Raw: the calorimetric Tout estimates and the measured Tout, no lag.
  - Fit: the per-case fit of L, k and τ, with the parameters in the title.
- **Events:** residuals plus event lines for all cases, with an AUC table against a baseline matched on current.
- **Spike detection beyond this test (not planned):** the information is only in the 4.8 kHz Spike captures
  themselves, per tap. Detecting spikes would need a tap-level model at that rate, a different study from the
  benchmark.
