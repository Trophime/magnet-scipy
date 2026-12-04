# Review: Bitter thick-slit Axi cooling (M9 Bitters)

Review started 2026-12-02, last updated 2026-12-03.

Summary: BUG, the mean cooling model updates only the first Bitter's hw/dTw; Dh is an
unweighted mean; the bore clearances are included in Sh.

## Geometry: 3D holes vs Axi thick slits

Bitter slits in 3D: rings of n (96/128) round holes dh=2 mm, sh=π mm² at radius r. Axi thick slit
(python_magnetgmsh axi/Bitter.py): annulus of width eps = n·sh/(2πr) (python_magnetgeo Bitter.equivalent_eps,
area-preserving, 0.11–0.31 mm) cut over the full plate height. Robin factor (python_magnetgeo get_params
filling_factor) = n·π·dh/(4πr) = real wetted perimeter / both annulus walls → correct for thick slits only.

filling_factor is GEOMETRY, independent of the cooling model/scenario. Never use it to
switch cooling off (e.g. sealed clearances = no cooling channel / no Robin, not ff = 0).

Slit0 / Slit(N+1) are the bore clearances (r1−innerbore ≈ 0.3 mm, outerbore−r2 ≈ 0.25 mm), ff = 1.

## Intended cooling levels

mean/grad (no "H") = ONE hw/Tw/dTw for the whole Bitters; meanH etc. = one per slit.

Fix (option 1) committed python_magnetsetup 79ca510 (msite_to_assembly, calcul24, not pushed): create_params_bitters_cooling
+ bitters_cooling_name → single set `<mname>_Channel` / `Channel` (as Insert), built in setup.magnet_setup after
the Bitter loop; create_params_bitter no longer writes per-Bitter mean set; Robin + Flux stats use it.

NB the numerical_commissioning setup stage imports the magnetdb-duckdb-demo SUBMODULE python_magnetsetup
(editable in its venv), not ~/github/python_magnetsetup → needs commit/push + submodule bump to take effect.

## Issues found (M9Bitters-newBi08 run, Tw 14)

1. BUG python_magnetcooling feelpp.py `_extract_parameter_updates`, global (mean) branch: writes only
   `p_params["hw"][0]` / `["dTw"][0]` (M9Be after natsort). M9_newBi08 kept defaults hw 58222.1, dTw 12.74;
   M9Be got h 63457 and the whole-stack dT 41 K. Global channel also uses Dh[0], L[0], Sh = Σ both Bitters.
2. python_magnetsetup jsonmodel create_params_bitter: Dh_<bitter> = unweighted mean of [gap, holes…, gap]
   → 1.79 / 1.515 mm instead of 2 mm.
3. Sh includes bore clearances: 16 % (Bi) / 48.5 % (Be) of flow area → U = Q/ΣSh 13.4 m/s vs 18.5 m/s holes-only
   (h ×1.29 Montgomery); clearances (Dh 0.5–0.6 mm) carry less flow at equal Δp but their walls get the hole h.
4. Annulus over full height kills radial conduction through webs (holes occupy only 7–20 % of circumference).

## Clearances

Clearance question written up in [bitter_cooling_clearances.md](bitter_cooling_clearances.md) (2026-12-02), incl. the gap
between two consecutive Bitter (Bi outer 340→340.25, Be inner 342.705→343; 2.455 mm unknown: tube? or one
shared 3 mm annulus, which per-Bitter channels can't express) and Bitters-level bores 199.9/500.1 inconsistent
with Bitter-level 199.705/500.25. Waiting for real geometry (drawings) before changing the model.

- Real clearances certainly < 0.25 mm, smallest on the outermost Bitter. Zero-width clearance
  should not be a cooling channel (else unweighted Dh → 1.6 mm instead of 2).
- Bore clearances are NOT plain annuli — the inner/outer cylinders facing the plates have
  rectangular axial grooves (slits along z). Clearance channel = annulus + n_s grooves (w × d): Sh, Dh, ff of
  Slit0/Slit(N+1) must come from that section; g≈0 → grooves only, Dh = 2wd/(w+d), ff = n_s·w/(2π r_plate).
  Groove dimensions still unknown (written into [bitter_cooling_clearances.md](bitter_cooling_clearances.md)).

## Results

### Rerun with single cooling set

calcul22 ~/runs/M9B_mean1, 2026-12-02, mean, fuzzy 1, thick slits, 33 kA:
Rtot +9.1/+8.3/+7.9/+7.5 % at Tw 4/10/14/20 vs R_M9Bitters_18MW.csv; Be +7.8…+6.8 %, Bi +9.5…+7.7 %;
hw_Channel 55.9k→66.2k W/m²K (Montgomery T factor), dTw 41–43 K. Bench: table is ~1–3 % BELOW measured
→ FE ~6–8 % above measured. Earlier +4.5 % was hidden by Bi default cooling.

### Cooling-model comparison

calcul22 ~/runs/M9B_{mean1,grad,meanH,gradH}, 2026-12-02, same setup otherwise:
Rtot vs table Tw4→Tw20: mean +9.1→+7.5, grad +7.6→+5.9, meanH +9.7→+8.1, gradH +7.8→+6.4 %.
H models: Be better (+5.4…+4.4 gradH), Bi worse. grad/gradH flow from ΔP = 127.2/119.6 l/s vs pump-curve 115.1
(mean*) → part of their lower R is a flow overestimate (Constant friction). gradH clearances hw 44–54k vs holes
58–63k; meanH clearances hw higher than holes (same U, smaller Dh). No model closes the gap.

### ΔP-driven reruns for all levels

calcul22 ~/runs/dp/M9B_*, 2026-12-02, python_magnetcooling 446adac, all converged
it 5–6, peak RSS 3.1 GB → Feel++ FS-manager leak fixed: Rtot Tw4→Tw20 mean +7.5→+6.0, meanH +7.8→+6.3,
grad +7.6→+5.9, gradH/gradHZ +7.8→+6.3 % (grad* identical to before). Robin T profile (mean/grad/gradHZ)
changes R < 0.1 %; global vs per-channel ≈ 0.3 % (127.3 vs 119.7 l/s). Flow +10 % (115→127) → R −1.5 % only.
Per channel Be +4.9, Bi +7.7 % at Tw 10. Gap shrinks ~0.1 %/K with Tw.

⇒ cooling-model choice and flow cannot explain the +6–8 %: look at h level (fuzzy 1.0 used; pipeline
default 1.7 for Bitters), clearance geometry, resistivity ρ(T) / material data, or the reference.

Earlier (inconsistent) results: Bitters Rtot +4.4…+4.7 %, Be +7 %, Bi +4 % vs R_M9Bitters_18MW.csv.

## Related

- Numerical commissioning pipeline (Feel++ script; internal-face flux and np>1 U.h5 bugs fixed).
- Montgomery Dh units fix: correlations.py used Dh in cm (h 2.51× low) until 2026-12-01.
