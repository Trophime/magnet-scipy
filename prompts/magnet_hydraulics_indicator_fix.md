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
   Temperature and load terms (see "Temperature and load" below): **no
   viscosity term**; a river-temperature term `teb` in the flowmeter-based
   fits (`Q/n`, `R`) only; a load term in the Bitter loop (exchanger approach
   `Tin − teb` for now, the field, currents or `Ptot` once tested).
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

Separation with `teb`, approach `Tin − teb` and heating `P/(ρ c_p Q)`
(M9 Bitter loop, 4 357 plateaus at n ≥ 2000 rpm, both pumps steady, insert
flow as an extra term), per K:

| | `teb` | approach `Tin − teb` | heating along the magnet |
|---|---|---|---|
| `Q/n` (flowmeter) | −0.15 % | −0.37 % | ≈ 0 |
| `ψ` (no flowmeter) | −0.02 % (≈ 0) | **+0.58 %** | −0.02 % |

Conclusions:

- **No viscosity correction.** The water's own temperature has no
  measurable effect on the pressure-only `ψ`, whether from the river (`teb`)
  or from Joule heating along the magnet (12–24 K at high power); viscosity
  would give about −0.15 %/K. Something tied to the current offsets the
  expected drop with heating (thermal expansion or magnetic loading
  narrowing the channels? hypothesis).
- **`teb` acts on the flowmeters only:** they read 0.11–0.16 % low per K of
  river temperature (0.2–0.37 %/K of `Tin` in the first pass). Hence a `teb`
  term in the flowmeter-based fits, none in `ψ`.
- **Load effect in the Bitter loop.** When the approach widens, the Bitter
  loop moves along its pump curve (`Q/n` down, `ψ` up): more resistance in
  the Bitter path. About 4 % over the usual approach range (4–11 K), i.e.
  ±2 % around the mean. Not the water temperature (`teb` has no effect), not
  the shared pipe (the effect grows when the insert flow is included), not
  the Bitters' own heating. The insert loop does not show it (its `ψ` is
  insensitive to all three temperatures). Guess: a field- or load-dependent
  deformation of the Bitter stack. Untested.
- **Impact on the findings:** the large ones stand (M9Bitters +8 % in
  2020–21, M25032101 +1.3 bar on 2025-07-30, M23072801's July 2024 rise: `ψ`
  at fixed speed +4 %, `R` somewhat overstated as `Tin` rose 14 → 20 °C).
  Bitter drifts of 1–2 % over months (newBi09, newBi08 2025) need the load
  term before they are read as changes.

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
- Does the Bitter-loop load effect follow the field, the currents or `Ptot`?
  Test with the pupitre `Field` channel, the currents and `Ptot`; avoid
  river-side quantities (`debitbrut` may read ~10 % high, see the energy
  balance notes).

## Verification

- newBi10: July vs September indicator difference < 0.5 % (no real change).
- M10Bitters: Bitters-only assemblies no longer offset by ~4.5 % from the
  adjacent assemblies with an insert.
- M9Bitters: the 2020–21 rise (+8 % in ψ at 2780–2800 rpm) is preserved.
- Flowmeter-based residuals no longer correlate with `teb`; Bitter `ψ`
  residuals no longer correlate with the load variable.
