# magnet_hydraulics.py: speed- and cross-loop-independent resistance indicator

Status: proposed 2026-12-03, not implemented.
Script: [examples/magnet_hydraulics.py](../examples/magnet_hydraulics.py).

## Problem

The current magnet-resistance indicator `ψ = (ΔP − ΔP0)/n²` (ΔP = HP − BP of
the magnet's loop, ΔP0 fitted per assembly, n = pump speed) is biased by two
effects found on the Bitter runs:

1. **Pump-speed dependence (1–2 %).** The exponent of ΔP(Q) is not 2
   (m ≈ 1.93–1.98 on M9 Bitters, 2.05–2.13 on M10Bitters) and ΔP0 is not exact,
   so ψ changes with n. When the speed mix changes between periods, ψ moves
   without any resistance change. Example: M9Bitters-newBi10, July 2026 at
   2780 rpm vs September 2026 at 2070–2370 rpm: ψ +2 %, while ΔP and Q are
   unchanged at equal speed (2370 rpm: 14.5 → 14.6 bar, 111.4 → 111.7 l/s).
2. **The other loop's flow changes the measured ΔP.** On M10, at RpmB 2700 and
   the same Bitter flow (118 vs 119 l/s), HPB − BP = 19.8 bar with the insert
   loop stopped and 18.8 bar with it at ~145 l/s (−5 %). BP rises by
   ~0.14 bar per (Q_H / 100 l/s)². Bitters-only assemblies therefore show ψ
   ≈ 4.5 % higher. The "two bands" seen in some M9 insert periods are likely
   the same effect seen from the insert side. Check: [scratchpad
   m10/bp_check.py, results summarised in the M10 section of the session].

## Proposed fix

1. In `extract_plateaus`, also record the other loop's flow `Q_other`
   (`FlowH` for a Bitter magnet, `FlowB` for an insert; from the housing
   config of the other GR) and `BP`.
2. Fit per magnet (and housing):
   `ΔP = c[assembly] + R[assembly]·Q² + R_c·(Q + Q_other)²`
   (linear least squares; optionally `R·Q^m` with a single `m` per magnet).
   `R_c` is fitted **per loop** (see "M9 layout" below: the two loops do not
   see the same value). Report `R_c` and its uncertainty.
   Temperature terms (see "Temperature and load" below): **no viscosity
   term, no load term**. One flowmeter term per loop, on that loop's own
   inlet temperature, in the flowmeter-based fits (`Q/n`, `R`) only:
   `β_H·(TinH − T_ref)` on `log(FlowH/RpmH)` (any assembly with an insert,
   and any insert history) and `β_B·(TinB − T_ref)` on `log(FlowB/RpmB)`.
   Fit `β` per flowmeter (housing and loop) from within-day variation (day
   fixed effects), not as one constant. `ψ` gets no temperature term.
3. Indicators, all as % residuals over time:
   - pressure residual at the same `Q` and `Q_other`: uses the flowmeters;
   - flowmeter-free variant: fit `ΔP = c[assembly] + a·n² + s'·n_other²` and
     `Q = b·n` (per assembly) and track the residuals of each at comparable
     speed (the drift directions of the (φ, ψ) plane keep their meaning:
     magnet R ↑ → ΔP residual ↑ and Q residual ↓; flowmeter → Q only;
     pressure sensors → ΔP only; pump wear → both down).
4. Report trends per assembly, not across reassemblies (steps at
   reassembly are not trends).
5. Default `--n-min 2000` (2600 leaves too few plateaus for some magnets).

## M9 layout and the cross term (checked 2026-12-04)

From the M9 cooling-circuit schema (`slides/energy_deck/project/slides/circuit.html`):
both magnet pumps draw from a common header at the heat-exchanger outlet
(which also feeds the power-supply loop); HP1/HP2 are at each pump outlet;
Flow1/Flow2 per branch; the branches merge at the magnet outlet, where Tout
and **BP** are measured. So `HP_x − BP` = branch x + the section shared by
both flows between the merge and the BP tap → term in the **total flow**.

Test on 21 068 M9 plateaus with both pumps steady (16 assemblies, M9Be
experiments; `c` and `R` per assembly, one `R_c` per loop), in bar per
(100 l/s)²:

| | insert `HPH − BP` | Bitters `HPB − BP` |
|---|---|---|
| `R_c·(QH+QB)²` | +0.216 ± 0.004 | +0.072 ± 0.003 |
| `R_o·Q_other²` (alternative) | +0.46 | +0.11 |
| rms without → with | 0.352 → 0.328 bar | 0.210 → 0.207 bar |

- Sign as the schema predicts in both loops; `BP` itself rises with the
  total flow (+0.141), so the loop's fixed-pressure point is downstream of BP.
- Not one common pipe: the insert loop sees 3× the Bitter value (different
  shared lengths, or model mismatch absorbed: corr(Q², Q_tot²) = 0.91).
  Hence `R_c` per loop.
- Size: at 2800 rpm a change of the other loop's flow by ~10 l/s moves `ΔP`
  by ~0.05 bar. It does **not** explain the +1.3 bar of M25032101's insert
  `ΔP` at the 2025-07-30 Bitter change (newBi08 → newBi09): that step is a
  real change of the insert loop.
- M8 and M10 have the same layout as M9 (user, 2026-12-04). Same test on
  M10 (21 007 plateaus, 29 assemblies): `R_c` = +0.092 ± 0.005 (insert),
  +0.023 ± 0.005 (Bitters), `BP` vs total flow +0.127 — same sign as M9,
  smaller. The opposite sign found earlier on M10 was an artefact of a cruder
  check (per-file medians, no per-assembly `R`). In both housings the insert
  loop sees 3–4× the Bitter value.
- M10 assemblies without an insert: the Bitter `ψ` is ~4.5 % (~1 bar at
  2700 rpm) higher. The insert branch is bypassed then, with no flow in the
  insert position (user), so the total flow is the Bitter flow alone and the
  shared term would *lower* `HPB − BP` by a few hundredths of a bar. Since
  `HPB − BP` is the drop along the Bitter path, the Bitter path itself is
  more resistive in these assemblies: `R` 13.9 / 14.4 / 14.4 / 15.4 / 14.5
  vs 12.9–14.1 for the neighbouring assemblies with an insert (+6–10 %;
  exception 2026-03: 13.3). Likely the hardware in the bore instead of the
  insert (closing or narrowing the inner-bore channel) — a guess. Handled by
  `c[assembly]`, `R[assembly]`; no cross-loop correction involved.

## Temperature and load (checked 2026-12-04)

Question: should `ΔP` be corrected for the water viscosity, which varies a
lot with temperature along the loop? Expected size from friction: at fixed
`Q`, `ΔP ∝ μ^(2−m)`, with `2 − m ≈ 0.02–0.09` and `μ` −2…−2.5 %/K, i.e.
−0.05…−0.2 %/K (1.5–6 % over 30 K).

Temperatures (cooling schema, user): `Tin` is the heat-exchanger outlet on
the magnet side; the river side enters at `teb`, leaves at `tsb`, flow
`debitbrut` (switched by relays on `Ptot`). So `Tin` mixes season (`teb`) and
load (the exchanger approach `Tin − teb` widens with the heat load and with a
lower river flow).

First pass, `Tin` as the only temperature (plateaus n ≥ 2000 rpm, 4 500–5 500
per magnet, fitted within each assembly):

| | M9Be | M10Bitters | M19071101 |
|---|---|---|---|
| fitted viscosity exponent (friction expects ≈ +0.05) | −0.151 ± 0.006 | −0.133 ± 0.006 | −0.151 ± 0.006 |
| `ΔP` vs `Tin` at fixed measured `Q` | +0.47 %/K | +0.84 %/K | +0.56 %/K |
| `ΔP` vs Joule heating along the magnet | +0.05 %/K | +0.02 %/K | +0.06 %/K |
| viscosity alone would give | −0.16 %/K | −0.19 %/K | −0.13 %/K |

The sign is opposite to viscosity: the flowmeters read low as `Tin` rises,
so at fixed *measured* flow the true flow, and `ΔP ∝ Q²`, is higher.

The model used below, on plateaus with both pumps steady and n ≥ 2000 rpm:
`log y = α[group] + cubic(log n) + κ·(n_other/n)² + Σ β_k·X_k`, with
`y = HP − BP` (`ψ`, no flowmeter) or `Q/n` (flowmeter); `100·β` in % per
unit of `X`. `group` = assembly, assembly × month, or assembly × day: with
day groups only the variation within a day is used, which removes slow
drifts and anything that changes from one day to the next.

### Bitter loop: no load effect

A first separation (M9 Bitter loop, assembly groups) with `teb`, the
exchanger approach `Tin − teb` and the heating along the magnet
`P/(ρ c_p Q)` gave `ψ` +0.58 %/K of approach, `Q/n` −0.37 %/K: it looked
like a load-dependent Bitter resistance. The load test (4 327 M9 Bitter
plateaus, 13 assemblies;
[benchmarks/hydraulic_temperature/](../benchmarks/hydraulic_temperature/)
`extract.py`, `load_test.py`) rules that out:

- `Field`, `IB`, `IH`, `Ptot`, force-like terms (`IB²`, `IB·IH`) and the load
  history (EWMA of the Bitter power and of `Ptot`, half-life 5–120 min) do
  not replace the approach: alone they lower the `ψ` rms only from 1.41 to
  1.36–1.39 % (approach: 1.26 %), and next to it the approach coefficient
  stays +0.54…+0.64 %/K. `Field` in pupitre is a function of the currents
  (`Field ≈ 1.01·IH + 0.24·IB`, rms 0.5 T), not an independent variable.
- The +0.55 %/K comes from two assemblies (M9_A200220_00 +0.90,
  M9_A220118_00 +0.62); it is ≈ 0 in the others, all newBi08/09/10 included.
- It is not a response within a run:

  | groups | `ψ` vs approach | `ψ` vs `Field` | `ψ` vs `Ptot` |
  |---|---|---|---|
  | assembly | +0.55 %/K | +0.22 %/T | +0.03 %/MW |
  | assembly × month | +0.13 %/K | +0.19 %/T | +0.03 %/MW |
  | assembly × day | **+0.03 ± 0.015 %/K** | +0.08 %/T | 0 |

  Within a day the only trace is `Field` +0.08 %/T on `ψ` (≤ ±0.4 % over
  25–36 T), with `Q/n` flat, so not a resistance change; below the noise.
- What remains is a day-to-day association: something that changes between
  days moves both the approach and the Bitter `ΔP` (plant configuration,
  other housings sharing the exchanger, pumps or valves in service? untested).
- The M9Bitters 2020–21 rise is not load: by quarter, the `ψ` residual of
  M9_A200220_00 climbs steadily (−3.9 → −2.1 → −1.0 → +0.3 → +0.7 → +1.1 →
  +1.3 → +1.8 %) while the approach swings with the seasons (11.1, 5.6, 7.6,
  6.5, 9.1, 7.1, 8.2, 8.8 K).

### Flowmeters: one term per loop, on the loop's inlet temperature

Within a day, at fixed pump speed
(`benchmarks/hydraulic_temperature/flowmeter_tin.py`):

| loop | `Q/n` vs `Tin` | `ψ` vs `Tin` | plateaus |
|---|---|---|---|
| M9 insert (`FlowH`, `TinH`) | −0.16 ± 0.005 %/K | 0.000 ± 0.007 | 7 812 |
| M10 insert (`FlowH`, `TinH`) | −0.16 ± 0.026 %/K | 0.000 ± 0.012 | 7 037 |
| M9 Bitters (`FlowB`, `TinB`) | −0.15 ± 0.005 %/K | +0.03 ± 0.01 | 4 327 |
| M10 Bitters (`FlowB`, `TinB`) | +0.08 ± 0.02 %/K | +0.17 ± 0.04 | 4 808 |

- The flow reading drops with the inlet water temperature while `ψ` stays
  flat: if the true flow dropped at fixed speed, the operating point would
  move along the pump curve and `ψ` would rise. So it is the meter reading,
  not the flow. With `Tin` in the fit, `teb` adds nothing (−0.02 %/K).
- `teb` only looked right before because it follows `Tin` across seasons;
  within a day `teb` hardly changes while `Tin` follows the load.
- M10 Bitters: not usable. `extract.py` does not run
  `check_flow_probe`, and M10 Flow2 has had zero dropouts since 2019 (meter
  replaced April 2018). Rerun with the flow-probe repair before quoting it.
- Across days and months the M10 coefficients swing by up to ±1 %/K (season,
  meter changes and faults mixed in): estimate `β` from within-day variation
  only.
- Size: `Tin` spans about 15–25 °C, i.e. about ±0.7 % on `Q` and ±1.4 % on
  `R ∝ 1/Q²`.
- An electromagnetic meter should be insensitive to the water temperature;
  a differential-pressure meter at a fixed density would drift by only
  0.01–0.02 %/K. The meter type decides whether −0.15 %/K is plausible.

### Conclusions

- **No viscosity correction.** The water's own temperature has no
  measurable effect on `ψ`, whether from the river (`teb`) or from Joule
  heating along the magnet (12–24 K at high power); viscosity would give
  about −0.15 %/K.
- **No load term.** Not supported within a run, and the between-assembly
  coefficient is a co-variation, not a response.
- **One flowmeter term per loop, on that loop's `Tin`,** fitted per
  flowmeter from within-day variation, in `Q/n` and `R` only.
- **Day-to-day noise of about 1 %:** `ψ` scatter is 1.26 % rms within an
  assembly and 0.34 % within a day. Drifts of 1–2 % over months need several
  days of data before they are read as changes.
- **Impact on the findings:** the large ones stand (M9Bitters +8 % in
  2020–21, M25032101 +1.3 bar on 2025-07-30, M23072801's July 2024 rise: `ψ`
  at fixed speed +4 %, `R` somewhat overstated as `Tin` rose 14 → 20 °C).

Flowmeter calibration (energy balance, magnet side): Flow1/Flow2 read about
11 % low (`k_cal ≈ 0.89`). Relative indicators and trends are unaffected (a
constant scale cancels; `ψ` uses no flowmeter), but absolute `Q/n` is ~11 %
higher in reality and absolute `R = ΔP/Q²` is ~1/0.89² ≈ **1.26× too high**
(M9Bitters ≈ 6.9 rather than 8.7). Correct before comparing with resistances
computed from the geometry (friction fits) or deriving channel velocities.
The flowmeters' temperature sensitivity may be part of the same calibration
problem: check whether `k_cal` varies with season.

## Open questions

- Is there a strainer/filter between the HP and BP taps, and what is done to
  it at a reassembly? (Several "drops at reassembly": M9Bitters 2020-02 and
  2023-01, newBi08 2025-01; M10Bitters 2019-10 without assembly change.)
- What type are the M9/M10 flowmeters (electromagnetic, differential
  pressure, …)? It decides whether the −0.15 %/K temperature sensitivity is
  plausible, and whether it is part of the ~11 % low reading.
- What changes from one day to the next and moves both the exchanger
  approach and the Bitter `ΔP` (M9_A200220_00, M9_A220118_00)?
- M10 Bitter flowmeter temperature term: rerun with `check_flow_probe`.

## Verification

- newBi10: July vs September indicator difference < 0.5 % (no real change).
- M10Bitters: Bitters-only assemblies no longer offset by ~4.5 % from the
  adjacent assemblies with an insert.
- M9Bitters: the 2020–21 rise (+8 % in ψ at 2780–2800 rpm) is preserved.
- Flowmeter-based residuals no longer correlate, within a day, with the
  loop's `Tin` (`TinH` for `FlowH`, `TinB` for `FlowB`).
