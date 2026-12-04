# Robin cooling conditions from pump rpm and ΔP

Notes, 2026-12-03.

Question: what is needed to estimate the Robin boundary conditions that model magnet cooling, knowing only the
rpm of each magnet's pumps and, possibly, the ΔP of the primary loop (the loop that cools the magnets)?

## Robin condition: what it needs

The Robin condition −k ∂T/∂n = h (T − T_w) needs two things on each cooling channel i: the heat transfer
coefficient h_i(z) and the water temperature T_w,i(z). Both come from three quantities:

1. the water velocity U_i in each channel,
2. the inlet temperature T_in,
3. the heat each channel removes, which comes from the FE solution itself, so the problem is coupled and
   solved by iteration.

Pump rpm and ΔP can only give the first one.

## 1. Velocity per channel

### From rpm alone

- Pump affinity laws (see [below](#pump-affinity-laws-what-n-is)): Q ∝ n and H ∝ n². The primary loop is
  closed, so there is no static head and the system curve is ΔP_sys ≈ R_sys·Q² (turbulent flow). The operating
  point therefore scales linearly with speed: **Q = k·n**.
- k is set by where the pump curve meets the system curve at one reference speed. To get it you need either:
  - the pump curve H₀(Q) at nominal speed, the number of pumps and how they're arranged (parallel or series),
    and R_sys = magnet + piping + primary side of the heat exchanger + valves and filters; or
  - one calibration against a trusted flowmeter.
- k is a property of the installed hydraulic circuit, not of the pump. A new insert or Bitter changes
  R_magnet, and therefore k. Either recompute k from the pump curve and the new magnet's resistance, or
  recalibrate.
- Not all of Q reaches the magnet: subtract any branch taken off the pump flow (converter cooling, bypass) to
  get Q_m = Q_pump − Q_branches.
- Then split Q_m among the parallel channels. They all see the same ΔP, so solve:
  - ΔP_m = (f_i·L_i/Dh_i + ΣK_i)·ρU_i²/2 for every channel i
  - Σ Sh_i·U_i = Q_m

  This needs the geometry of each channel (Sh, Dh, L, roughness), a friction law f(Re, ε/Dh) such as
  Colebrook or Blasius, and the singular losses K (inlet/outlet headers, plate-to-plate steps in a Bitter
  stack).

### From ΔP

- If ΔP is measured across the magnet (pressure taps at the inlet and outlet flanges), the same equations give
  each U_i directly; Q is not needed.
- If it is measured across the pump or the whole primary loop, subtract the losses outside the magnet first:
  ΔP_m = ΔP_meas − R_extra·Q². R_extra is not measured, so this needs Q again, or a calibration of R_extra.
- Errors are smaller on this route: U ∝ √(ΔP/f), so δU/U ≈ ½·δΔP/ΔP − ½·δf/f. Errors in ΔP and in the
  friction factor are halved.
- Third option: ΔP across the pump plus rpm, inverted through the pump curve H(Q, n) = n²·H₀(Q/n), gives Q.
  This is badly conditioned wherever the pump curve is flat.

### With both rpm and ΔP

The system is overdetermined, which is useful in two ways:

- **Calibration:** estimate one unknown, typically a friction multiplier on the magnet or R_extra, either once
  per housing or online.
- **Fault detection:** a higher ΔP at the same rpm points to clogging or a closed valve; a lower ΔP points to
  pump wear, cavitation or a leak through a bypass.

## 2. h from U

- h_i = Nu·λ_w/Dh_i, where Nu comes from a correlation in (Re, Pr): Dittus–Boelter, Gnielinski or
  Montgomery, plus a viscosity correction near the wall if needed.
- Water properties are taken at the local T_w.
- h ∝ U^0.8, so a 10 % error in Q gives about 8 % in h.
- The correlation is the largest uncertainty, typically ±20–30 %. Short interrupted channels, misaligned
  holes and developing flow are not what the correlations were fitted on. This is where a per-design
  correction factor, calibrated once, is justified.

## 3. T_w(z): this needs more than rpm and ΔP

- Energy balance along each channel: ρ·c_p·Q_i·dT_w/dz = q'_i(z), with T_w(0) = **T_in**. Here q'_i(z) is
  the heat flux into the channel per unit length, taken from the FE solution. The mean version is
  T_w = T_in + P_i/(2ρ·c_p·Q_i).
- **T_in cannot be derived from rpm or ΔP.** Either measure it, or model the heat exchanger:
  - T_in = f(secondary-side inlet temperature, secondary flow, primary flow, the exchanger's UA, total heat
    load), which brings in secondary-side data and its own uncertainty;
  - plus any mixing with branch return flows upstream of the magnet inlet.
- Measured T_out, if available, is a free check: T_out − T_in = P/(ρ·c_p·Q_m) gives Q_m independently of the
  hydraulics.

## Minimum list of what is needed

| Item | Source |
|---|---|
| Pump curve(s), number and arrangement of pumps | manufacturer datasheets |
| Loop topology: branches, bypasses, where the flowmeter and pressure taps sit | P&ID / installation drawings |
| R_extra (losses outside the magnet) | one calibration: ΔP vs Q at a few speeds |
| Channel geometry per magnet: Sh, Dh, L, roughness, headers | magnet design data |
| Friction law and K values | correlations, adjusted with the calibration above |
| Heat transfer correlation and its correction factor | correlation, calibrated once per design |
| T_in, or a heat exchanger model plus secondary-side data | sensor or extra model |
| Actual pump speed, not the set point (or the set point with a lag model) | drive data |

**Recommendation:** use ΔP across the magnet as the main input for U_i. It needs neither the pump curve nor
R_extra, and its errors are halved. Use rpm → Q as the consistency check and for fault detection. Calibrate k,
R_extra and the friction multiplier once per housing and magnet configuration. Without a measured T_in or a
heat exchanger model, h can be estimated but not T_w, so the Robin condition stays incomplete.

Two practical points: the logged pump speed may be a set point rather than the measured speed, and it lags the
real speed by tens of seconds. A flowmeter used for calibration needs its own bias checked first.

## Pump affinity laws: what n is

**n is the pump's rotational speed**, in rpm or rad/s; here, the "Rpm" signal of each magnet's pump.

For the same pump (same impeller diameter), moving from a reference speed n₀ to a speed n gives:

- flow: Q/Q₀ = n/n₀
- head (pressure rise): H/H₀ = (n/n₀)², which as a pressure is ΔP_pump = ρ·g·H
- shaft power: P/P₀ = (n/n₀)³

The units of n don't matter because only the ratio n/n₀ appears. They do set the units of k in Q = k·n: with
Q in l/s and n in rpm, k is in (l/s)/rpm.

Caveats:

- **n is the speed actually reached, not the requested one.** If the logged Rpm is a set point, it differs
  from the real speed during ramps.
- **With several pumps per magnet, n is the speed of each running pump.** Their arrangement (parallel or
  series) and how many are on change the combined pump curve, so k changes as well.
- **The laws hold only between operating points similar to each other.** Q ∝ n relies on the system curve
  being purely quadratic (closed loop, fully turbulent). At low speed, when Re falls, the friction factor
  rises and Q ends up a little below k·n.

## Diagnostic plot: Flow vs Rpm from pupitre data

Cheap, uses existing data, and tests Q = k·n directly. Already looked at for M9 (flow proportional to Rpm
through the origin); the next step is doing it systematically.

### What it shows

- **Slope k for each magnet and each configuration.** Colouring points by date or installed magnet, a jump in
  k shows the system curve changed (new insert, valve position).
- **Whether the line passes through the origin.** A non-zero intercept points to a flowmeter offset or a flow
  branch that doesn't scale with speed.
- **Curvature at low Rpm.** Q falling below k·n at low speed shows the Reynolds number effect on friction,
  i.e. where Q ∝ n stops holding.
- **Drift over months or years.** A slow decrease in k at fixed configuration suggests pump wear or fouling.
- **Sensor faults** show up as outliers: flow stuck at zero, flow clamped at a ceiling, points off the line.

### What it can't show

- **The absolute flow.** Only k relative to the flowmeter, so any flowmeter bias goes straight into k.
  Independent check: T_out − T_in = P/(ρ·c_p·Q).
- **The magnet's share of the flow.** If the flowmeter is upstream of a branch (converter cooling, for
  example), Q includes that branch.

### How to make it meaningful

1. **Deal with the lag.** If the pupitre Rpm is a set point, flow follows it with a delay of tens of seconds.
   Either keep only steady plateaus (Rpm constant for longer than the lag), or shift Rpm by a lag estimated
   from cross-correlation. Otherwise ramps show up as hysteresis loops.
2. **Filter out faulty samples:** flow = 0 dropouts, values stuck at a clamp, pumps that are off.
3. **One plot per pump group**, coloured by date or magnet configuration.
4. **Fit both Q = k·n and Q = a + k·n**, then plot the residuals against n.

### More informative, if HP/BP pressures are logged

- **ΔP against Rpm²** should be linear through the origin; its slope reflects the whole system resistance.
- **ΔP against Q²** gives the hydraulic resistance of the part of the loop between the pressure taps. Compare
  it directly with the value computed from the magnet's channel geometry: the most direct check of the
  friction law that sets U in the Robin condition.
