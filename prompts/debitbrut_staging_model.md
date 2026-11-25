# River-water flow (`debitbrut`) vs power: a staged, delayed relay model

Investigation of 2026-11-18, for the M9_M23072801 examples and benchmarks:
we need `debitbrut(t)` (cold/river side of the main heat exchanger, [m³/h])
from the simulated power. `python_magnetcooling` has a hysteresis model for
it (`hysteresis.py`, `WaterFlow.debitbrut`, `fitting.fit_hysteresis_parameters`).
The aim is to make that model reliable.

## Summary

- `debitbrut` is **staged** (river pumps): a rest level `q0` plus 3 steps.
  The steps depend on power, not on the direction of change: there is almost no
  power hysteresis. The wide loops seen on ramps come from a **time delay of
  about 15–25 s** between the power crossing a threshold and the flow step.
- The input that best explains the stages is **`Ptot`**, not `Pmagnet`. Its
  thresholds are the same on M9 and M10 and stable from 2021 to 2026:
  up ≈ **3.9 / 10.35 / 15.05 MW**, down ≈ 3.25 / 10.05 / 15.0 MW.
- The current `python_magnetcooling` estimator has reproducible defects (below).
  On the campaign it crashes or returns no levels on 5 of 6 files fitted one by
  one. Fitted on the other files, it gives an RMSE of 17–45 m³/h, against
  10–16 m³/h for the relay model.

## Data

- Campaign: the 6 powered pupitre files of `examples/M9_M23072801/`
  (2023-09-11 → 09-16), resampled to 1 s.
- Multi-year: 2 082 powered M9/M10 pupitre files 2021-01 → 2026-10
  (`~/LNCMIG-Data/records/srv-data-install/`), 13 740 steady plateaus
  (Pmagnet within 0.08 MW for ≥ 3 min). For each plateau: `dq = median(debitbrut)
  − q0`, where `q0` is the file's median at Pmagnet < 0.3 MW.

## Findings

### Levels

| stage | `dq` [m³/h], M9 2023 | range of yearly medians 2021–2026 (M9, M10) |
|---|---|---|
| 0 | 0 (`q0` ≈ 990 in Sept. 2023, ≈ 950 in Feb. 2023) | — |
| 1 | +94 | 77–119 |
| 2 | +166 | 160–190 |
| 3 | +258 | 220–298 (rising over the years) |

`q0` follows the river conditions, so it is an input like `teb`, not a fitted
constant. In the campaign, the transitions themselves are ramps of about
20–40 s; a first-order output lag of 8 s fits best.

### Thresholds (plateaus, so no delay effect)

Error-minimising thresholds, ascending (`P_prev < P`) vs descending plateaus:

| k | `Ptot` up M9 / M10 | `Ptot` down M9 / M10 | `Pmagnet` up M9 / M10 |
|---|---|---|---|
| 1 | 3.89 / 3.91 | 3.25 / 3.07 | 3.28 / 3.39 |
| 2 | 10.35 / 10.46 | 10.05 / 10.15 | 9.10 / 9.20 |
| 3 | 15.05 / 15.17 | 15.10 / 15.09 | 13.31 / 13.36 |

- Misclassification on ascents is lower with `Ptot`: k=1 1.7–2.4 % vs
  4.3–5.0 % with Pmagnet; k=3 5.7–6.6 % vs 9.7–11.4 %.
- Per year, the `Ptot` up thresholds are k=1 3.81–3.93 MW every year on both
  housings and k=3 14.95–15.11 MW, except in the periods below. They look
  like round PLC set points (4 / 10.5 / 15 MW?).
- Power hysteresis: ≈ 0.7 MW (k=1), ≈ 0.3 MW (k=2), ≈ 0 (k=3).
- Anomalous periods with higher thresholds: M10 2024 (k=2 11.9, k=3 17.9),
  2021 k=3 (15.9 M9, 17.6 M10). A few 2021 plateaus stay at stage 0 at high
  power. Probably fewer river pumps were available.
- In the campaign, a 30 s dip from 13.3 to 12.2 MW Pmagnet on 2023-09-16 18:07
  drops one stage and climbs back once the power returns. This is consistent
  with k=3 having no hysteresis.

### Site-wide

M9 and M10 almost never run together (6 overlaps in 2019–2026). When they do,
both files record the same `debitbrut` (2025-01-27: 1032 / 1032 m³/h), and on
2024-02-08 (both powered) it reaches 1650 m³/h, above stage 3. The flow is
site-wide; the real input is probably the **site** power. For single-magnet
runs, that is the housing's `Ptot`.

### Delay (campaign transients)

- Up-switches on staircase runs happen 12–28 s after the power step, always
  on the same plateau (P = 3.28, 9.39, 13.63 MW).
- Fitting a delayed relay (`x(t − τ)`) or a confirmation timer (condition held
  for τ) gives the same error. τ ≈ 14–22 s on `Ptot`; on `Pmagnet`, τ ≈ 26 s.
- τ and the power hysteresis width trade off on ramps, so fit thresholds on
  plateaus and τ on transients.

### Validation on the campaign (RMSE [m³/h], 1 s)

| held-out file | current tool, n_levels=4, fitted on the other 5 | relay on Pmagnet, fitted on the other 5 | relay on Ptot, fitted on the other 5 | relay on measured Ptot, multi-year plateau thresholds, only τ fitted | relay on `1.108·P + 0.42` |
|---|---|---|---|---|---|
| 09.11 | 24.9 | 16.6 | 18.1 | 13.6 | 13.8 |
| 09.13 | 16.6 | 13.8 | 13.8 | 13.7 | 13.7 |
| 09.14 am | 42.6 | 11.8 | 12.1 | 11.8 | 11.8 |
| 09.14 pm | 42.6 | 16.6 | 16.8 | 16.4 | 16.4 |
| 09.15 | 35.8 | 12.9 | 12.9 | 12.6 | 12.6 |
| 09.16 | 44.8 | 27.7 | 16.7 | 10.2 | 25.5 |

The thresholds from the multi-year plateaus transfer to the campaign
transients with no refit (mean 13.1 m³/h).

### `Ptot` from a simulation

A simulation gives Pmagnet only. Over the multi-year plateaus,
`Ptot ≈ 1.12·Pmagnet + 0.2 MW` (p90 residual 0.2 MW, both housings). On the
campaign, `1.108·Pmagnet + 0.42` (rms 0.19 MW). The pump term (Rpm³) is not
separable there because it is collinear with the current.

Mapping errors of 0.1–0.2 MW matter only when the power sits right at a
threshold: the 09.16 dip at Ptot ≈ 15.0–15.2 MW, the last column above. The
simplest equivalent is Pmagnet thresholds 3.3 / 9.1 / 13.3 MW (up).

## Defects in `python_magnetcooling` (reproduced)

1. `multi_level_hysteresis` never uses `low_values[1:]`: leaving level k
   jumps to `high_values[k-1]` or `low_values[0]`.
2. `estimate_hysteresis_parameters` counts an ascending/descending transition
   only if `dx` has the right sign at that very sample. A switch that lags into
   a power plateau (`dx = 0`) is the normal case here, and it is discarded.
   Example: x = [1, 4, 4, 4, 4, 1, …], y steps at the 4th sample → no threshold.
3. `n_levels=None` treats every distinct value of a noisy signal as a level:
   400 levels and 0 thresholds on a 2-level test, and an "ascending thresholds
   must be in ascending order" crash on 4 of 6 campaign files.
4. KMeans on the raw noisy signal flips the cluster near the boundary, creating
   spurious transitions. On a noisy synthetic case, the true (5, 3) is
   estimated as (2.0, 4.2): up < down, which `multi_level_hysteresis` then
   rejects.
5. The thresholds are means of x at the transition. With a delay they are
   biased by `τ·dP/dt` (up too high, down too low), which produces the fake wide
   hysteresis: 4.2/10.3/14.8 up vs 1.5/6.4/9.9 MW down on the campaign.
6. `WaterFlow.from_file` accepts scalar thresholds (the docstring format
   `"thresholds": [5, 10, 15]`), but `debitbrut()` then fails with
   `TypeError: 'int' object is not subscriptable`. `examples/waterflow_debitbrut_example.py`
   passes 4 low/high values for 3 thresholds, which `debitbrut()` rejects.
7. `debitbrut(P)` has no time and no state: each call restarts from the initial
   level, so it cannot be used pointwise (e.g. in an ODE right-hand side), and a
   delay cannot be expressed.

### Status of the fixes (2026-11-19)

Fixed in python_magnetcooling on branch `fix/hysteresis-estimator` (from
`msite_to_assembly`, not committed yet), with tests (153 passed, 1 skipped):

| defect | fix |
|---|---|
| 1 `low_values[1:]` unused | stacked semantics documented; `UserWarning` when `low_values[k] != high_values[k-1]`; estimator returns stacked values |
| 2 lagged switch discarded | direction = last move of x larger than `x_tol` (new, default 1 % of the x range), so jitter on the plateau does not flip it |
| 3 noisy y without `n_levels` | more than `MAX_AUTO_LEVELS` (20) distinct values → `UserWarning` and empty result |
| 4 noise flips / inversion | new `min_dwell` (merge short runs); median instead of mean; levels with ascending ≤ descending or out of order are rejected (`diagnostics["rejected_levels"]`, `UserWarning`) |
| 6 scalar JSON thresholds | `WaterFlow.from_file` raises `ValueError`; docstring and `examples/waterflow_debitbrut_example.py` fixed (that example also crashed on its plot) |
| 5 delay bias, 7 no state | documented only; they need the time-aware model below |

`fit_hysteresis_parameters` passes `min_dwell` through. On the campaign
(`n_levels=4`), every file now gives 3 consistent levels. The global fit gives
up thresholds of 3.29 / 9.39 / 13.63 MW, exactly the staircase plateaus. The
down thresholds (1.29 / 6.5 / 9.88 MW) are still biased by the delay.

Per-file RMSE of the global fit [m³/h]:

| | 09.11 | 09.13 | 09.14 am | 09.14 pm | 09.15 | 09.16 | mean |
|---|---|---|---|---|---|---|---|
| before | 22.5 | 16.3 | 38.5 | 38.5 | 31.1 | 44.5 | 31.9 |
| after | 27.3 | 16.6 | 20.8 | 26.9 | 21.0 | 24.3 | 22.8 |

For comparison, the delayed relay on measured Ptot reaches about 13. The
python_magnetrun copy (`processing/hysteresis.py`) still has the old code;
the plan is to make it import from python_magnetcooling.

## Proposed model (`python_magnetcooling`)

Independent relays, one per stage (the stage count is the number of relays that
are on, so stages can be skipped):

```
s_k(t) = 1 if x(t − τ) > U_k ; 0 if x(t − τ) < D_k ; s_k(t⁻) otherwise
q*(t)  = q0 + Σ_k Δq_k · s_k(t)
τ_q dq/dt = q* − q                      (pump ramp, τ_q ≈ 8 s)
```

- Input `x` = `Ptot` [MW], or `Pmagnet` with a linear map `a·P + b`.
- Parameters: `U_k`, `D_k` [MW], `Δq_k` [m³/h], `τ` [s], `τ_q` [s]; `q0` is an
  input (river conditions), or the measured rest level.
- API sketch: a `StagedFlow` dataclass with `simulate(t, x, q0)` (vectorised
  over a trajectory) and a stateful `step(t, x)` for time-steppers. Read and
  write it through the existing `WaterFlow` JSON `"hysteresis"` section, with
  new keys `input`, `delay_s`, `lag_s`, `increments`, and keep reading the old
  format.
- Fitting, in three separate steps:
  1. **Levels**: rolling median (≈ 9 s), then histogram peaks of `q − q0`
     (no KMeans on raw data).
  2. **Thresholds** from steady plateaus, split into ascending/descending, by
     minimising misclassification per stage boundary. This is robust to the
     delay.
  3. **τ, τ_q** on the transients, by minimising the flow RMSE with the
     thresholds fixed.
- Keep `multi_level_hysteresis` and `estimate_hysteresis_parameters` for
  backward compatibility. Fix 1, 2, 3, 4 and 6 there, or deprecate them in
  favour of the new model. This should be decided with the downstream users
  (python_magnetrun, magnetdb-duckdb-demo, the M2 2026 project).

## magnet-scipy side

- `debitbrut` does not feed back into the magnet ODE, so it can be computed
  after the simulation on the simulated `P(t)` with `simulate()`, which is
  enough for the HX cold side `Q_cold = ρcp·debitbrut·(tsb − teb)` in the
  benchmarks. The tier-1 cooling model (`prompts/cooling_model.md`) would need
  `step()`, or the relay state as a discrete state handled with events.
- For M9_M23072801: `q0` from each file's rest level, increments
  [94, 166, 258] m³/h, and either measured `Ptot` (checks) or `1.108·P + 0.42`
  (simulation).

## Open questions

1. Can the site confirm the river-pump PLC logic (set points, timer, input
   signal)? These estimates suggest Ptot ≥ 4 / 10.5 / 15 MW, a timer of
   ≈ 15–20 s, and little or no power hysteresis.
2. Is the input the site total (sum over housings)? 2024-02-08 (both powered,
   1650 m³/h) is the only case to test it on.
3. What changed in M10 2024 and in 2021 (higher thresholds, some plateaus stuck
   at stage 0)? A pump out of service?
4. The stage-3 increment drifts (220 → 300 m³/h, 2021 → 2026): river level,
   pump wear, or a meter change?

Scripts and intermediate CSVs live in the session scratchpad only (not kept).
They should become `examples/cooling_investigations/debitbrut_staging.py` if
this goes further.
