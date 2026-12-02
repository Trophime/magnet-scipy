# Bitter cooling: bore clearances and the gap between two Bitter

Open question found while reviewing the Axi model of the M9 Bitters cooling
(thick slits, 2026-12-02). Not fixed: it needs the real geometry first.

## What the model assumes

python_magnetgeo `Bitter.get_params` gives each Bitter `NCoolingSlits + 2`
cooling channels:

- channels 1..N: the hole rings (`CoolingSlit`, n holes of `dh` = 2 mm,
  `sh` = π mm² each): `Dh = dh`, `Sh = n·sh`;
- channel 0, `Slit0`: the **inner clearance**, between `innerbore` and the plate
  (`r[0]`): `Dh = 2·(r[0] − innerbore)`, `Sh = π·(r[0]² − innerbore²)`;
- channel N+1, `Slit<N+1>`: the **outer clearance**, between the plate (`r[1]`)
  and `outerbore`, same formulas.

The cooling model treats the clearances as water channels: both faces of every
plate are cooled as if water flowed in the clearance, with the same `hw` as in
the holes (mean, grad), or with their own `hw` at the same velocity as the holes
(meanH: flow ∝ Sh), or with a velocity solved from the common ΔP (gradH, gradHZ,
gradHZH).

## M9Bitters-newBi08 (DuckDB setup; same values in hifimagnet-projects)

| Bitter | plate r [mm] | innerbore | outerbore | inner gap | outer gap | holes Sh | clearances Sh | clearances / Sh |
|---|---|---|---|---|---|---|---|---|
| M9_newBi08 | 200 – 340 | 199.705 | 340.25 | 0.295 mm (370 mm²) | 0.250 mm (534 mm²) | 4725 mm² | 905 mm² | 16 % |
| M9Be | 343 – 500 | 342.705 | 500.25 | 0.295 mm (636 mm²) | 0.250 mm (786 mm²) | 1508 mm² | 1421 mm² | **48.5 %** |

- The same 0.295 / 0.250 mm appear for both Bitter and every 18 MW plate set
  (`M9_Bi_18MW_08/09/10`, `HL-41`, hifimagnet.cases benchmark): nominal values
  copied between files, not per-magnet data. The older `M9Bitters/M9_Bi.yaml`
  has 1.0 / 1.0 mm.
- The `Bitters` object has its own bores, **inconsistent** with its Bitter:
  `innerbore = 199.9`, `outerbore = 500.1` (0.1 mm gaps) against 199.705 and
  500.25 on the Bitter.
- **The real clearances are certainly smaller than 0.25 mm, especially on the
  outermost Bitter** (user, 2026-12-02). The values above overstate them.

Effect of the clearance width on the single mean/grad channel of the stack (all
four clearances at the same width, Q = 115 l/s at 33 kA; **plain annulus, no
grooves**, see next section):

| clearance | clearances Sh | share of ΣSh | `U = Q/ΣSh` | `Dh` (unweighted mean) | M9Be clearances / Sh |
|---|---|---|---|---|---|
| 0.295 mm | 2563 mm² | 29.1 % | 13.1 m/s | 1.718 mm | 50.9 % |
| 0.250 mm | 2172 mm² | 25.8 % | 13.7 m/s | 1.700 mm | 46.8 % |
| 0.100 mm | 869 mm² | 12.2 % | 16.2 m/s | 1.640 mm | 26.0 % |
| 0.050 mm | 434 mm² | 6.5 % | 17.3 m/s | 1.620 mm | 14.9 % |
| 0 (no clearance) | 0 | 0 | 18.5 m/s | 1.600 mm | 0 |

The velocity moves toward the holes-only value as the clearances shrink, but
the unweighted `Dh` moves the wrong way: a clearance stays a channel whatever
its width, with `Dh = 2·gap`, so at zero width the mean is 1.6 mm instead of the
2 mm of the holes. A clearance of zero (or negligible) width should not be a
cooling channel at all (with a plain annulus; with grooves see below).

## The clearance is not an annulus: grooved cylinders (user, 2026-12-02)

The parts facing the plate on the inner and on the outer side are **cylinders
with rectangular slits along z** (axial grooves). A clearance channel is the thin
annulus between the plate and the cylinder **plus** the grooves cut in the
cylinder. `Sh` and `Dh` of channels 0 and N+1 must come from that cross-section,
not from `π·(r[0]² − innerbore²)` and `2·gap`.

Notation, inner side (outer side the same with `r[1]`, `outerbore`, grooves cut
in the inner face of the outer cylinder):

- `r_p = r[0]` plate face, `r_b = innerbore` cylinder face, `g = r_p − r_b`
  radial gap;
- `n_s` grooves of width `w` (tangential) and depth `d` (radial), assumed over
  the full height of the Bitter.

Cross-section (`d ≪ r_b`, groove curvature neglected):

```
Sh = π·(r_p² − r_b²) + n_s·w·d
P  = 2π·r_p + 2π·r_b + 2·n_s·d     (plate face + cylinder face; each groove adds its 2 sides,
                                     its bottom replaces the land it removes)
Dh = 4·Sh / P
```

Limits, and why one `Dh` is not enough:

- **`g = 0`** (plate on the cylinder): each groove is a closed rectangle,
  `Sh = n_s·w·d`, `P = 2·n_s·(w + d)`, `Dh = 2wd/(w + d)`. The general formula
  does not reduce to this: it still counts the lands (`≈ 4π·r_b`) as wetted.
- **`0 < g ≪ d`** (expected here, `g` < 0.25 mm): annulus and grooves are two
  sub-channels in parallel with very different `Dh` (`2g` against
  `≈ 2wd/(w+d)`). At equal ΔP, `U ∝ Dh^(5/7)` (Blasius), so the grooves carry
  most of the flow and a single `4·Sh/P` underestimates the `Dh` that sets `h`.
  Treat the grooves and the annulus as separate sub-channels (gradH-like split),
  or the grooves only when `g` is negligible.

Heat transfer (Axi Robin on `Slit0` / `Slit<N+1>`, i.e. the plate face at `r_p`):

- `g` not negligible: the whole face is wetted, but faces of grooves and faces of
  lands see different velocities (groove `U` against the much lower annulus `U`);
- `g ≈ 0`: only the groove openings are wetted, `ff = n_s·w / (2π·r_p)`. This is
  geometry, like the hole `ff`. The parts of the face on the lands conduct into
  the cylinder (near-adiabatic if it is an insulator).

What this changes in the sections above:

- The annulus `Sh` (370–786 mm² per clearance at 0.25–0.295 mm) and
  `Dh = 2·gap` (0.5–0.6 mm) are **not** the clearance channels. The grooves add
  `n_s·w·d` and set `Dh`. Whether the clearances' share of `ΣSh` (16 % on
  M9_newBi08, 48.5 % on M9Be today) goes up or down depends on `n_s`, `w`, `d`:
  "the real clearances are smaller than 0.25 mm" makes the annulus smaller, not
  necessarily the channel. For scale: on the M9Be inner side a 0.1 mm annulus is
  215 mm², which is 54 grooves of 2 × 2 mm.
- "Zero gap means no cooling channel" holds only for a plain cylinder. With
  grooves, zero gap means **channel = grooves only**, `Dh = 2wd/(w+d)`, wetted
  fraction `n_s·w/(2π·r_p)`. It is no channel only if the grooves are sealed.
- Between two Bitter (next section): if the part between 340.25 and 342.705 mm
  is a cylinder grooved on both faces, case 2 below applies with two grooved
  channels, each computed as above.

## The gap between two consecutive Bitter

Between M9_newBi08 (outer face r = 340) and M9Be (inner face r = 343):

```
r = 340      340.25            342.705      343
  | Bi outer |   2.455 mm      | Be inner   |
  | clearance|  (tube? wall?)  | clearance  |
  |  0.25 mm |                 |  0.295 mm  |
```

The model has **two independent channels**, `M9_newBi08_Slit13` (0.25 mm) and
`M9Be_Slit0` (0.295 mm), each cooling one face with the hole `hw`. What sits
between 340.25 and 342.705 mm is not described. Possible cases:

1. **A tube, clearances sealed** (no flow): both faces close to adiabatic
   (or conducting into the tube); `Slit13`/`Slit0` are not cooling channels:
   no `Sh` contribution and no convective Robin condition.
2. **A tube, clearances open** (as modelled): two thin, high-friction channels
   (`Dh` 0.5–0.6 mm); with equal ΔP their velocity is about 0.45× the hole
   velocity (Blasius), so they need gradH-type flow splitting, not the hole `hw`.
3. **No tube, one water annulus 340–343 mm**: a single channel shared by the two
   Bitter, wetting both faces, `Dh` = 6 mm, `Sh` ≈ 6437 mm², more than all the
   holes of M9Be. The geometry cannot express it today: channels are defined per
   Bitter (`Bitter.get_params`), not per Bitters.

The same applies to any Bitters with several Bitter, and to the bore
clearances of the stack (inner of the first Bitter, outer of the last).

## Why it matters

- **Flow area**: the clearances are 27 % of the total `Sh` of the stack.
  With `mean`, `U = Q / ΣSh` = 13.4 m/s at 33 kA (Q = 115 l/s); through the
  holes only it would be 18.5 m/s, i.e. h ×1.29 (Montgomery, `U^0.8`).
- **Hydraulic diameter** of the single mean/grad channel: unweighted mean of
  every channel, 1.709 mm for the stack (2 mm holes, 0.5–0.6 mm clearances);
  flow-weighted at equal ΔP it would be 1.814 mm, `Sh`-weighted 1.603 mm
  (biased by the clearances).
- **Wall cooling**: the plate faces are cooled with the hole `hw` (mean, grad)
  or the hole velocity (meanH), which over-cools them if the clearances carry
  little or no flow.
- Bitters results with these assumptions (mean, fuzzy 1, thick slits, before the
  single-channel fix of python_magnetsetup): R +4.4 … +4.7 % against
  `R_M9Bitters_18MW.csv` (M9Be +6.5 … +7.4 %, M9_newBi08 +3.6 … +4.2 %).
  M9Be, with half its `Sh` in clearances, is the furthest off.

## To do

1. **Get the real geometry**: drawings / assembly notes of the M9 Bitters bore
   tubes (inner, outer, and between M9_newBi08 and M9Be): is there a tube, are
   the clearances sealed (seals, glue, wrap)? Fix the `innerbore`/`outerbore`
   values (Bitter and Bitters levels) accordingly: below 0.25 mm, smallest on
   the outermost Bitter. For each grooved cylinder face (inner of M9_newBi08,
   both faces between M9_newBi08 and M9Be, outer of M9Be): `n_s`, `w`, `d`,
   groove length (full height?), radial gap `g`, cylinder material.
2. **Sensitivity** (after the single-channel fix of python_magnetsetup): rerun
   the 4 Bitters cases (Tw 4/10/14/20 °C, 33 kA) with the clearances removed
   from the cooling channels (not in `Sh`, no convective Robin condition on
   `Slit0`/`Slit<N+1>`); compare R with the reference.
3. **Model**, depending on 1:
   - grooved cylinders (expected case): python_magnetgeo `Bitter` describes the
     bore grooves (per side: `n_s`, `w`, `d`) and `get_params` computes `Sh`,
     `Dh` and `ff` of channels 0 / N+1 from the grooved cross-section (grooves
     only when `g` is negligible; grooves + annulus as sub-channels otherwise);
     a plain cylinder (`n_s = 0`) gives back today's annulus;
   - sealed, or negligible width without grooves: a way to declare a clearance as not cooled
     (python_magnetgeo `Bitter.get_params`: no cooling channel 0/N+1;
     python_magnetsetup: no Robin, or Neumann 0, on `Slit0`/`Slit<N+1>`), so
     that it no longer enters `Sh` nor the mean `Dh`;
   - open: use gradH (velocity per channel from ΔP), keep the clearances;
   - one shared annulus between two Bitter: a channel defined at the Bitters
     level, wetting the outer face of one Bitter and the inner face of the next.
4. Make the `Bitters` bores consistent with its Bitter (or derive one from the
   other).

## Code involved

- python_magnetgeo `Bitter.get_params` (channels 0 and N+1: annulus `Sh`,
  `Dh = 2·gap`, `ff = 1`; no groove description in `Bitter` yet);
- python_magnetsetup `jsonmodel.create_params_bitter`,
  `create_params_bitters_cooling`, `create_bcs_bitter`, `bitter.py` (Flux
  statistics);
- python_magnetcooling `thermohydraulics` (`_distribute_flow`: Sh-proportional
  for mean/meanH; `_solve_velocity` for grad*) and `feelpp.py` (global channel).

Related: [inductance_matrix_fem.md](inductance_matrix_fem.md) (thick slits also
used for the inductance setups), `numerical_commissioning.py` (`mesh` stage adds
`--thickslit` for Bitters).
