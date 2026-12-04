# Hydraulic fits: Flow vs pump speed and related — meaning and values

Notes, 2026-12-04. Fits made with [examples/magnet_hydraulics.py](../examples/magnet_hydraulics.py)
(per magnet, MagnetDB experiments) and the housing-wide pupitre analysis of 2026-12-03.
Notation: n = pump speed, Q = flow (flowmeter), ΔP = HP − BP of the magnet's loop.
See also [robin_bc_from_pump_rpm.md](robin_bc_from_pump_rpm.md) (pump affinity laws) and
[magnet_hydraulics_indicator_fix.md](magnet_hydraulics_indicator_fix.md) (pending fix).

## 1. Flow vs speed: Q = k·n (or Q = a + k·n)

- **k = Q/n** [l/s per 1000 rpm]. By the pump affinity laws, the operating point is where the
  pump curve (scaled by n²) meets the system curve ΔP = R·Q². Both scale as n², so Q/n is the
  same at every speed. k is set by the pump and the loop resistance together: a more resistive
  magnet gives a smaller k.
- **a**, the intercept, should be **0**: the loop is closed, so there is no static head to
  overcome. A non-zero a means a flowmeter offset or a branch whose flow does not scale with
  speed.
- **k against n should be flat.** It falls a few % below about 1500 rpm, where the lower
  Reynolds number raises friction.

| Loop | k [l/s per 1000 rpm] |
|---|---|
| M9Bitters | 50–52 |
| newBi08 | 41–43 |
| newBi09 / newBi10 | 46.3 / 46.7 |
| M10Bitters | 41–46 |
| M9 inserts | ≈ 47–50 |
| M19071101 in M10 | 52–55 |

Intercepts came out within ±2 l/s.

## 2. Resistance: ΔP = ΔP₀ + R·Q² (model A)

- **R** [bar per (100 l/s)²] is the hydraulic resistance between the taps. For N parallel
  channels, each with flow area Sh, length L, hydraulic diameter Dh, friction factor f and
  singular losses ΣK:

  R = ρ / [2·(Σᵢ Shᵢ / √(fᵢ·Lᵢ/Dhᵢ + ΣKᵢ))²]

  In SI units, multiply by 10⁻⁷ to get bar per (100 l/s)². This is the number to compare with
  the magnet geometry.
- **ΔP₀** should be close to 0. A non-zero value is a pressure-sensor offset, a height
  difference between the taps (ρ·g·Δz ≈ 0.1 bar per metre), or a sign that the law is not
  exactly quadratic.

| Loop | R | ΔP₀ [bar] |
|---|---|---|
| M9Bitters | 8–9.3 | +0.19 … +0.35 |
| newBi08 | 15–17 | +0.10 … +0.25 |
| newBi09 | 11.9 | +0.23 |
| newBi10 | 11.4 | +0.27 |
| M10Bitters | 12.5–16 | −0.16 … −0.51 |
| M9 inserts | 9.3–10 | |
| M19071101 (M10) | 7.9–9.5 | |

## 3. Reynolds scaling: ΔP = C·Q^m·μ^(2−m) (model C)

- **m** gives the flow regime:
  - 2: turbulent with fully rough walls, or dominated by form losses (inlets, outlets, bends);
  - 1.75: smooth-pipe turbulent (Blasius);
  - 1: laminar.
- With m close to 2 the viscosity term, and therefore water temperature, hardly matters.
- **Found:** m = 1.91–1.98 on M9, i.e. dominated by form losses. On M10Bitters m = 2.05–2.13,
  which is not physical; it goes with M10's negative ΔP₀, so something other than the Bitters
  contributes (pressure-sensor offset, or the insert loop's effect on BP).

## 4. Pump curve in normalised form: ψ(φ) = c₂·φ² + c₁·φ + c₀

- With **ψ = ΔP/n²** and **φ = Q/n**, the affinity laws reduce every operating point to one curve
  per pump group: the pump's head curve minus any losses between the pump and the taps. Each
  magnet adds one point, where ψ = R·φ² meets it.
- **The coefficients only mean something inside the fitted range** (φ ≈ 41–53). An ideal pump
  curve is ψ ≈ ψ₀ − K·φ² (ψ₀ = head at zero flow); the fits do not extrapolate to that
  (c₀ = 9.34 in the corrected Bitter fit is not a real zero-flow head).
- **What matters is the local slope:** dψ/dφ ≈ −0.06 to −0.09 bar per (1000 rpm)² per
  l/s per 1000 rpm, about the operating point.

| Fit | ψ(φ) |
|---|---|
| Insert loop (H), raw | −2.34·10⁻³ φ² + 0.143 φ + 0.938 |
| Bitter loop (B), raw | −2.47·10⁻³ φ² + 0.173 φ − 0.074 |
| Bitter loop (B), offset removed | 1.71·10⁻³ φ² − 0.228 φ + 9.34 |

**The slope links k and R.** With s = dψ/dφ:

dk/k = −(dR/R) / (2 − s·φ/ψ)

For the Bitter loop (ψ ≈ 2.3, φ ≈ 51, s ≈ −0.06) the denominator is about 3.3. Check:
newBi08 has 87 % more resistance than M9Bitters, ln(16.3/8.7) = 0.63, which predicts
0.63/3.3 = 0.19; measured ln(51/41.5) = 0.21.

## 5. Tracking indicators

| Indicator | Units | Uses | Changes with |
|---|---|---|---|
| φ = Q/n | l/s per 1000 rpm | flowmeter + pumps | resistance, pump wear, flowmeter drift |
| ψ = (ΔP − ΔP₀)/n² | bar per (1000 rpm)² | pressure taps + pumps, no flowmeter | resistance, pump wear, pressure sensors |
| R = (ΔP − ΔP₀)/Q² = ψ/φ² | bar per (100 l/s)² | both | resistance, plus the errors of both sensors |

Each kind of change moves the operating point (φ, ψ) in a different direction:

- **magnet resistance up:** along the pump curve (φ down, ψ up);
- **pump wear:** along a curve of constant R;
- **flowmeter drift:** horizontal;
- **pressure-sensor drift:** vertical.

Temperature sensitivity: φ moves −0.15 to −0.37 %/K of inlet temperature (a flowmeter effect),
ψ less than 0.1 %/K.

## Caveats

- ψ and R shift by 1–2 % with pump speed, because m ≠ 2 and ΔP₀ is not exact: compare at fixed
  speed.
- The other loop's flow also changes the measured ΔP (about 5 % on M10).
- Both are the pending items in [magnet_hydraulics_indicator_fix.md](magnet_hydraulics_indicator_fix.md).
