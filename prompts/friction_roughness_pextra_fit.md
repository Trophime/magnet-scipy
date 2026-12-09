# Fitting ε and Pextra per magnet: is it feasible?

Status: proposed 2026-12-04, feasibility study first, no fit implemented.
Depends on: [friction_per_magnet.md](friction_per_magnet.md) (to use the
result), [magnet_hydraulics_indicator_fix.md](magnet_hydraulics_indicator_fix.md)
(to clean the ΔP data).

## The question

The per-channel model is

    ΔP_m = (K + f(Re_i, ε/Dh_i)·L_i/Dh_i) · ρ U_i²/2   for every channel i
    Q    = Σ Sh_i U_i

There are two unknowns per magnet: K (= `Pextra`) and ε. They act on two
different things:

1. **The total flow vs ΔP.** This sets Tout and the global energy balance, and
   the measurements see it.
2. **How the flow splits between channels.** This sets the local
   temperatures, the hot spots and the voltage taps. No sensor sees it
   directly. With K dominant, U_i is about the same in every channel. With
   friction dominant, U_i ∝ √(Dh_i / (f_i L_i)). So the split follows from how
   much of the loss is K and how much is ε.

The data per cooling loop: HP, BP, flowmeter Q, pump speed (a set point, lags
10–30 s), Tin, mixed Tout (lags ~40 s), I and U, and the voltage taps. There
is no flow or temperature per channel.

## What the ΔP–Q data can tell apart

At fixed Q, K and the rough part of friction both give ΔP ∝ Q². Only the
dependence of f on Re separates them, through:

- the exponent m of ΔP ∝ Q^m: m = 2 − φ_f·(2 − m_f), where φ_f is the
  friction share of ΔP;
- the sensitivity to temperature at fixed Q: ΔP ∝ μ^(2−m), with μ set by Tin
  and by heating at current.

Colebrook local exponent m_f = 2 + d ln f / d ln Re:

| ε/Dh | Re = 5e3 | 2e4 | 5e4 | f at 2e4 |
|---|---|---|---|---|
| 0 (smooth) | 1.71 | 1.76 | 1.78 | 0.026 |
| 1e-3 | 1.73 | 1.81 | 1.86 | 0.028 |
| 5e-3 | 1.79 | 1.90 | 1.95 | 0.035 |
| 1e-2 | 1.84 | 1.94 | 1.97 | 0.041 |
| 3e-2 | 1.92 | 1.98 | 1.99 | 0.059 |

What has been measured so far (magnet_hydraulics, model C):
m ≈ 1.93–1.98 on M9 Bitters and **2.05–2.13 on M10Bitters**. An exponent
above 2 is not physical. It comes from the biases already identified: the ΔP0
offset, BP rising with the other loop's flow (~5 %), and maybe the strainer or
piping.

**First conclusion.** For rough channels the signal separating ε from K is
2 − m ≲ 0.05. That is the same size as the present biases, so with the
current data **the split is not identifiable for the Bitters**. Even a smooth
insert gives 2 − m ≈ 0.2 at most, so the insert needs clean data.

A second problem: losses in series between the HP/BP taps and the magnet
(R_extra·Q², i.e. piping, strainer, headers) are Re-independent and scale as
Q², exactly like K. Any K fitted from HP − BP is really K_magnet + R_extra,
expressed per channel. Unless the pressure taps sit on the magnet flanges,
K_magnet cannot be identified at all from the hydraulic data. This is the open
P&ID question in the indicator-fix plan.

## What the voltage taps add

A tap gives R_i(T), and so the mean conductor temperature of helix i (insert)
or of a Bitter section. T_i − Tin = water heating (∝ P_i / Q_local) + wall ΔT
(∝ P_i / (h A), with h ∝ U^0.8).

- **Level:** confounded with the fuzzy factor (a single scale on h), with α,
  and with ρ0. The low-current plateaus of the calibration staircase remove ρ0
  per tap; the fuzzy factor stays.
- **Pattern across taps:** this is the only witness of the flow split. A
  different K/ε split changes the relative U between channels with different
  Dh, and therefore the relative tap temperatures. The fuzzy factor scales all
  channels alike, so it does not change the pattern to first order.
- So the inserts (one tap per helix, ~10–14 taps) may carry the information.
  The Bitters (a few taps, holes and clearances mixed) probably do not.
- Order of magnitude to confirm in Phase 0: δU_i/U_i = 10 % ⇒ δT_i ≈ 3–4 K ⇒
  δR_i/R_i ≈ 1.2 %. The tap noise is far below that (see
  project notes on per-tap residuals). The limit is model error (h correlation,
  α), not noise.

## Prior information (reduces the fit to one parameter)

- **K from the geometry:** inlet/outlet losses (≈ 0.5 + 1.0), end pieces and
  collars of the insert, Bitter headers. Use handbook values (Idelchik). If K
  is fixed a priori, only ε remains, and it is identifiable from the total
  flow.
- **ε from the surface:** profilometer Ra on a spare plate or helix. The
  Ra → equivalent sand roughness conversion is itself uncertain (factor 2–5).
- **Bitter stack, hypothesis to check with the drawings:** the holes cross a
  plate and an insulating sheet at each junction, with small misalignment. Each
  junction is a singular loss K_j repeated every plate pitch p, which acts like
  a fully rough friction f_eq ≈ f + K_j·Dh/p. The Bitter "roughness" may then
  be mostly a junction loss. That would support a constant f for Bitters.
- **Factory or bench test:** a ΔP–Q measurement on the bare magnet, if one was
  done before installation, measures the magnet without R_extra. Look for it.

## Plan

### Phase 0: synthetic identifiability (no real data, decides go/no-go)

1. Build the forward model per magnet from the same geometry as the Feel++
   setup (python_magnetgeo `get_params`: Dh, Sh, L per channel). Parameters:
   K, ε, plus the nuisances R_extra, ΔP0, cross-loop coefficient s and
   flowmeter gain g (k ≈ 0.90 discrepancy seen with calorimetry on M9).
   → verify: with K = 1, ε = 12 µm it reproduces the Python solver's U per
   channel (`_solve_velocity`).
2. Operating envelope from real plateaus (magnet_hydraulics outputs per magnet:
   Q, pump speed, Tin, I ranges). Add realistic noise: pressure ±0.05–0.1 bar,
   flowmeter ±1 % plus the gain, Tin ±0.2 K.
3. Fit (K, ε) back with the nuisances free. Report the Fisher matrix,
   the K–ε correlation and the profile likelihood of ε, for:
   (a) hydraulics only; (b) hydraulics + calorimetric Q from Tout;
   (c) + tap pattern, using a cheap 0D thermal model per helix (energy balance
   per channel + Montgomery h, fuzzy free).
4. Gate: the split is usable if |corr(K, ε)| < 0.9 and σ(ε)/ε < 50 % in some
   case. Otherwise only an effective coefficient is identifiable: one f_eff or
   K_eff per magnet. Conclude per magnet type.
   → deliverable: `benchmarks/friction_identifiability.py` + a short report in
   this file.

### Phase 1: clean the hydraulic data (prerequisite for Phase 2)

Apply the indicator fix (cross-loop term, ΔP0 per assembly). Settle the
HP/BP tap locations on the P&ID, and whether R_extra can be estimated from the
piping or must stay a nuisance.
→ verify: refitted m ≤ 2 on M10Bitters; m stable between periods of the same
assembly.

### Phase 2: fit on real plateaus (only what Phase 0 says is identifiable)

Per magnet and per assembly: isothermal plateaus (pumps on, I ≈ 0) over the
widest Tin and speed ranges, then plateaus at current, with μ(T_m).
Cross-check the flowmeter gain with calorimetry (Tout on steady plateaus).
→ verify: residuals vs model C; parameters stable across assemblies of the
same magnet, apart from reassembly steps.

### Phase 3: inserts only, if the Phase 0 gate (c) passes

Use the taps of the commissioning staircases (numerical_commissioning runs,
e.g. M23072801). Take the (K, ε) pairs that fit the hydraulics equally well
(the valley from Phase 2) and run the Feel++ model for 2–3 of them. Check
whether the measured tap pattern selects one, with the fuzzy factor refitted
each time.
→ verify: the selected pair also predicts Tout and the taps of a run that was
not used in the fit.

## Expected outcome (prior, to be confirmed by Phase 0)

- **Bitters:** only one effective coefficient. Use `Constant` with a fitted f
  per magnet, or Colebrook with K fixed a priori and ε fitted. Both give the
  same total flow; the split between holes and clearances stays unvalidated.
- **Inserts:** the hydraulics give at best a weak split. The tap pattern is the
  only hope. Fixing K from the geometry and fitting ε is the fallback.

## Open questions

- Where exactly are HPH, HPB and BP? Do they include the strainer and headers?
- Are there isothermal (I = 0) pump plateaus over a wide Tin range in the
  pupitre data?
- Which inserts have one tap per helix, with the mapping known (M19071101,
  M23072801)?
- Bitter drawings: insulating sheet hole size vs plate holes, alignment
  tolerance, plate pitch.
- Was any bench ΔP–Q test done on a magnet before installation?
