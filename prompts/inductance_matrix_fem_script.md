# Inductance matrix of an assembly from Feel++: standalone script

Drafted 2026-11-30, revised the same day (source switch instead of zeroed
`U_`, cylindrical integrals, 3D). A script-only variant of
[inductance_matrix_fem.md](inductance_matrix_fem.md): no change to the
python_magnetsetup templates and no new python_magnetworkflows driver. It
works on the setup that `examples/numerical_commissioning.py --stages
setup,mesh` already writes, edits copies of its json and reuses
`python_magnetworkflows.solver` to build `U.h5` and the cfpdes toolbox.
Axi is usable today; 3D uses the same method once a 3D magnetic model
exists (see Prerequisites).

## Principle

Magnetostatics is linear (μ = μ₀ everywhere; linear model, σ constant).
For elements a, b (helix, Bitter coil, Supra part, …):

```
Λ_ab = ∫_Ωb A⁽ᵃ⁾ · J_b dV        M_ab = Λ_ab / (I_a I_b)
```

where A⁽ᵃ⁾ is the field of element a alone and J_b the current density of
element b **as it is when everything is on**. So the source and the weight
must be separated:

- **Source switch**: the magnetic source term is multiplied by a
  per-element factor, `f = on_a · J`. One run per element, `on_a = 1`,
  all others 0.
- **J is never switched**: the electric part (Axi: imposed `U`; 3D: the
  solved potential V) is the same in every run, so every element keeps its
  full J in the integral, and the current constraint is unchanged: the
  same current I flows in all the helices of an insert.

One run gives a whole column, so **K runs for the full K×K element
matrix**, in Axi and in 3D alike.

## Integrals in cylindrical coordinates (Axi)

Feel++ integrates an Axi model over the meridian plane: the measure is
`dr dz`, with r = `x`, z = `y`. Every **volume** integral needs the
`2πr` factor written in the expression; a **flux through the meridian
section** (a current) does not.

| Quantity | Integral | `*_hcurl` models, unknown `Atheta` = A_θ | `mag`, `thmag`, unknown `phi` = r·A_θ |
|---|---|---|---|
| source, magnetic eq. | | `f = materials_j_th*x` | `f = materials_j_th*x*x` |
| linkage Λ_ab | `∫_Ωb A_θ⁽ᵃ⁾ J_θ,b 2πr dr dz` | `2*pi*x*magnetic_Atheta*materials_j_th` | `2*pi*magnetic_phi*materials_j_th` |
| energy W (existing stat) | `½∫ A_θ J_θ 2πr dr dz` | `-pi*magnetic_Atheta*materials_sigma*(materials_U/2/pi)` | `-pi*magnetic_phi/x*materials_sigma*(materials_U/2/pi)` |
| current per turn (existing stat) | `∫ J_θ dr dz / N` (no 2πr) | `-materials_sigma*(materials_U/2/pi)/x/N_%1%` | same |
| Joule power (existing stat) | `∫ J²/σ 2πr dr dz` | `2*pi*materials_sigma*(materials_U/2/pi)^2/x` | same |

- Resistive conductors: `j_th = -σU/(2πr)` (`-sigma*U/2/pi/x`), so in A·J·2πr
  the 2πr cancels: the energy stat is `-½ A_θ σ U` per unit `dr dz`.
  Supras: the material's `j_th` must be the imposed `Js`; the same linkage
  expression then applies (no σ).
- Writing the linkage with `materials_j_th` keeps one expression for helices,
  Bitters and Supras, and matches the source term exactly.
- **Derivation check of the existing `MagneticEnergy` (2026-11-30).** The
  cfpdes Axi templates drop 2π and carry r explicitly (e.g. heat source
  `σU²/(4π²r)` = r·J²/σ), so each `integrate` must restore 2π:
  - `*_hcurl`: `c = r/μ`, `a = 1/(μr)`, `f = rJ` is the cylindrical vector
    Laplacian for A_θ times r; `B_z = ∂_rA_θ + A_θ/r`. Then
    `W = ½∫A_θJ_θ 2πr dr dz = π∫A_θJ_θ r dr dz`, and with
    `J_θ = −σU/(2πr)` this is `−½A_θσU`, the template expression ✓.
  - `mag`/`thmag`: `c = r/μ`, `β = (2/μ, 0)`, `f = r²J`; dividing by r gives
    `−Δ*φ/μ = rJ` (Grad-Shafranov), so φ = r·A_θ; `B_z = ∂_rφ/r`. Then
    `W = π∫φJ_θ dr dz = −φσU/(2r)`, the template expression ✓.
- **Numbers.** M23072801 at 31 kA, thmag_hcurl, every run after the
  parallel `U.h5` fix: `L = 2W/I²` = 2.31689e-3 (linear, np 1),
  2.31664e-3 (nonlinear, np 4), 2.31662e-3 (nonlinear, np 1), 2.31619e-3
  (grad), 2.31754e-3 (fuzzy 1.5) H; magnettools 2.3199e-3 H (−0.13 %,
  consistent with the truncated air box lowering L). The ±0.03 % spread is
  the J redistribution with σ(T) and the cooling model.
- 3D: plain `dV`, `Λ = ∫ A·J dV` (vector dot product, no 2πr).

## What the existing Axi setup already gives

- **J is imposed through a cell-wise field.** The conductor materials define
  `U = meshes_cfpdes_fields_U` (`Pdh0`, `$cfgdir/U.h5`) and
  `j_th = -sigma*U/2/pi/x`. `solver.init_field`
  ([solver.py:63](../../python_magnetworkflows/python_magnetworkflows/solver.py))
  builds `U.h5` from the parameters `U_<marker>`, which python_magnetsetup
  computes from the setup current I0 (insert.py:602-616,
  bitter.py:405-422): each section carries I0 per turn. `U.h5` is built
  once and is the same in every run.
- **Markers per element** (`prefix = "<mname>_"` in an assembly, empty for a
  single magnet):
  - helix i: material `Conductor_<prefix>H<i>`, markers `<prefix>H<i>_Cu<j>`;
  - Bitter coil b (e.g. `M9_Bi`, `M9_Be`): material
    `Conductor_<prefix><b>`, markers `<prefix><b>_B<j>`;
  - Supra part: source `Js` (imposed current density).
  - In Axi the rings `R<i>` are insulators and there are no current leads.
- **One material per element**, so the switch is a material property:
  `"on": "on_<label>:on_<label>"` plus a parameter `on_<label>`.
- **Current workflow limits** (not used by this script): `export.py` gives
  L for one magnet in `--mdata`, and M only for exactly 2 magnets with
  user-supplied `inductance`; `validate_magnet_config` rejects a zero
  current.

## 3D: same method, with the current constraint

- J = −σ∇V comes from the electric solve. The helices of an insert are in
  series through the rings and the current leads, so the same current
  flows in all of them: that is the constraint, imposed through the
  insert's lead potential (adjusted to the target I, or any value: M uses
  the measured I).
- Resistances and voltages are computed differently from Axi: from
  **voltage probes**, `R_k = (V(p_k) − V(p_k+1)) / I` between consecutive
  probe points (python_magnetgeo `Probe`, `type: voltage_taps`), not from
  `PowerH / I²` (the Axi export). The segments are tap to tap, as measured
  on the real magnet (they may include part of a ring or a lead), so the
  inductive part of a tap voltage needs matrix rows for the same segments:
  M[segment, circuit], the J-weighted linkage Λ integrated over the
  conductor between the two probes (partial inductance of the segment).
  This needs the probe points in the setup: python_magnetsetup doesn't
  write probe measures yet.
- The switch is again on the magnetic source only (`f = on_a · J`, J from
  the unswitched electric solve), so 3D also gives the full K×K matrix in K
  runs.
- In 3D the rings and the current leads conduct, so they are elements too
  (or are lumped with an adjacent helix; see Decisions).

## What the benchmarks consume

`examples/M9_M23072801/M9_A230801_00_inductances.csv` (elements H1…H14, B1,
B2, plus `_labels.csv`), `_pairs.csv` (H1H2…H13H14, B1, B2) and
`_summary.csv` (Helix, Bitter). Pairs and summary are block sums of the
element matrix (H1H2 = L₁ + L₂ + 2M₁₂ = 3.539e-6 ✓).
`benchmarks/tap_residuals.py` and `archive_metrics.py` read `_pairs.csv`.
So compute the element matrix once, derive pairs and circuits by block
sums, and write the same CSV formats so the FE and magnettools matrices
can be swapped directly.

## Number of runs: from the composition and the geometry

Computed, never hard-coded, from the geometry YAMLs written by `setup`
(`<wd>/setup/geometries/`; an `!<Assembly>` lists its `magnets`) and the
geometry in `setup.json`:

| Magnet | Elements, Axi | Extra elements, 3D | Read from |
|---|---|---|---|
| `!<Insert>` | one per helix: n_H | rings (n_R) and current leads (n_L) | `helices`, `rings`, `currentleads` |
| `!<Bitters>` | one per Bitter coil: n_B | — | `magnets` (`!<Bitter>`) |
| `!<Supras>` | per `!<Supra>`: 1, or one per double pancake / pancake / tape | — | `magnets`, `detail` |

- Axi: K = Σ n_H + Σ n_B + Σ n_S.
- 3D: K = Σ (n_H + n_R + n_L) + Σ n_B + Σ n_S, or the Axi count if rings
  and leads are lumped with a helix.
- Linkage method: **K runs** (+1 all-on check). Energy method (check only):
  C(C+1)/2 runs at circuit level, C = number of magnets.

Example M9_A230801_00 = M23072801 (14 helices, 13 rings, no current lead)
+ M9Bitters-newBi08 (M9_newBi08, M9Be), no Supra:
Axi K = 16 → 16 (+1) runs; 3D K = 29 (16 with rings lumped).

The script prints this plan (geometry, elements, runs, estimated time)
before solving and checks that every element maps to exactly one material
of the json (the YAML count and the json grouping must agree).

## Method (per run a)

1. Copy the json; add `on_<label>` parameters (1 for a, 0 otherwise) and
   the `on` property to each conductor material.
2. Magnetic conductor models: `f` → `materials_on*<original f>` (e.g.
   `materials_on*materials_j_th*x:materials_on:materials_j_th:x`). The heat
   and electric parts are untouched.
3. One stat per element in `PostProcess.magnetic.Measures.Statistics`,
   `"Linkage_<label>"`, `"type": "integrate"`, expression from the table
   above for the model's unknown, markers of the element.
4. Solve, export, read `Linkage_*` and `MagneticEnergy`.
5. Currents: Axi, I0 of the element's magnet (from `setup.json` currents,
   checked against the `Intensity_*` stats where the model has them); 3D,
   the measured lead current.

Checks:
- every run: `Σ_b Λ_ab = 2·MagneticEnergy` (the energy stat uses the
  unswitched J as weight), which tests the new stat and its 2πr;
- all-on run, **with caution**: field energy over the computational domain
  (air box included), `W_B = ∫_box (B_r² + B_z²)/(2μ) 2πr dr dz`, with
  `B_r = −∂_zA_θ`, `B_z = ∂_rA_θ + A_θ/r` (`*_hcurl`) or
  `B_r = −∂_zφ/r`, `B_z = ∂_rφ/r` (φ models).
  - The domain is finite. Both Axi templates impose A_θ = 0 (φ = 0) on
    `ZAxis` and `Infty`, at the air-box ratios `--air 8 6`. With that
    condition, `½∫A·J = W_B` holds for the truncated problem:
    `½∫A·J − W_B = ½∮_∂box (A × H)·n dS`, which is zero because A = 0 there.
  - So the check only tests the **expressions** (2πr, unknown, symbols,
    quadrature). It says nothing about the truncation: both sides miss the
    energy outside the box and include the compression of the field by
    A = 0 at finite distance. The truncation is checked by the air-box
    study (Validation 4), not by this identity.
  - If the outer condition changes (Neumann, Robin or an asymptotic
    far-field condition), the boundary term
    `½∮ A_θ H_t 2πr dl` on `Infty` is no longer zero and must be added.
  - Near the axis, A_θ ~ r and φ ~ r², but with P1 elements the φ form
    gives `B = ∇φ/r` ~ 1/r in the first element layer, so `W_B` of the φ
    models depends on the mesh at the axis (`--refine-axis`). Prefer
    `*_hcurl` for this check, and compare with a tolerance, not exact
    equality;
- symmetry `|M_ab − M_ba| / √(M_aa M_bb)`, then symmetrize;
- SPD (`eigvalsh`), coupling coefficients `k_ab < 1`;
- all-on run: `½ Iᵀ M I = MagneticEnergy`;
- energy method at circuit level (zero switches on whole magnets) as an
  independent check.

## Script outline

`examples/fem_inductance_matrix.py` (magnet-scipy, next to
`numerical_commissioning.py`):

1. **Host side**: `numerical_commissioning.py --stages setup,mesh` on the
   assembly, linear model, currents = nominal values.
2. **In the Feel++ image** (overlay venv), `mpirun -np NP python
   examples/fem_inductance_matrix.py <wd>/setup --out <prefix>`:
   - read `setup.json` (geometry, model, currents) → cfg/json; list the
     elements from the YAMLs, print the run plan, map them to materials;
   - build `U.h5` once (`init_field(..., mesh=f.mesh())`, Axi);
   - for each element: edit a json copy (steps 1-3), create the toolbox,
     solve, export, read the stats from that run's own output directory;
   - assemble M, run the checks, write `<prefix>_inductances.csv`,
     `_labels.csv`, `_pairs.csv` (helix pairs: same rule as magnettools),
     `_summary.csv`, and a json with `inductances` + packed
     `mutual_inductances` (`numpy.triu_indices(N, k=1)`) per circuit.
3. **Tests** (no Feel++): element counts from YAML fixtures (Insert with
   rings and leads, Bitters, Supras with each `detail`, an Assembly) in Axi
   and 3D; the json edits for both Axi unknowns (`Atheta`, `phi`); matrix
   assembly, block sums and packing order on synthetic stats.

## Validation

1. M23072801 alone: L_H against magnettools 2.3199e-3 H and the
   commissioning value 2.3169e-3 H.
2. M9_A230801_00: element matrix against `M9_A230801_00_inductances.csv`,
   circuits against the summary (L_B 1.8581e-2, M_HB 2.6920e-3 H).
   L_B is also confirmed by measurement (120 Hz Archive, 1.76–1.96e-2 H).
3. `thmag_hcurl` (A_θ) and `thmag` (φ) give the same matrix: tests the
   two forms of the cylindrical integral.
4. Air box (the domain is finite, A = 0 on `Infty`): repeat with `--air`
   (8, 6), (16, 12), (32, 24) until the L values change by < 0.5 %. The
   truncation lowers L (M23072801: −0.13 % against magnettools at (8, 6));
   if the far field behaves like a dipole, the error should scale roughly as
   (size/box)³, which can be used to extrapolate. Mutuals between distant
   elements are the most sensitive.

## Decisions needed

1. **Granularity of the "circuit" output.** Per magnet (insert, Bitters:
   2×2 for M9, matching `circuits.json`) or per supply/part (Bi and Be
   separately)? The element matrix covers both; only the block sums differ.
2. **3D elements**: rings and leads as their own elements, lumped with the
   adjacent helix (which one, for a ring between two helices?), or the
   voltage-probe segments directly (rows of M match the measured taps;
   K is then the number of segments)?
3. **Supra elements.** One element per Supra, or one per `detail` part?
   This sets n_S, and the setup has to write one `Js` per element.
4. **Model.** `thmag_hcurl` linear (tested in this pipeline) or `mag_hcurl`
   / `mag` (magnetic only, untested here).
5. **One process or one per run.** Rebuilding the toolbox K times in one
   Feel++ environment (as `solver.solve` does) or one `mpirun` per element.
6. **Where it lives.** A magnet-scipy example or, once validated, the
   `inductance.py` driver of [inductance_matrix_fem.md](inductance_matrix_fem.md).

## Prerequisites found in this checkout of python_magnetsetup

- **Supra `Js` is not written yet**: `create_params_supra` and
  `create_materials_supra` (jsonmodel.py) end in TODOs, and the
  `Js = I0·Nturns/Area` update in `supra.py` (lines 214-221) is empty. The
  setup must write `Js` (as the material's `j_th`) per Supra element.
- **3D magnetic model**: `magnetsetup.json` has empty entries for
  `cfpdes/static/3D` `thmag` and `thmagel`; only `thelec` has templates,
  with no energy stat.
- **3D current per circuit**: the insert lead Dirichlet condition uses one
  parameter `V0` (insert.py:213) with no magnet prefix, so in an assembly
  all circuits share it. Imposing each circuit's current needs one
  `V0_<mname>`. Voltage per helix needs the helix/ring interface markers
  in the post-processing.

## Risks

- Read the stats of each run from its own export (`feelppdb/<dir>/np_<NP>/`).
  Exports of earlier attempts stay in the other `np_*` folders: the
  `np_4` exports of 2026-11-30 09:50 and 10:29 (W = 1.83e5 and 2.66e5 J)
  predate the parallel `U.h5` fix and are wrong; every later run gives
  W ≈ 1.113e6 J (see "Integrals in cylindrical coordinates").
- The `on` material property must be accepted in the magnetic model
  expressions (it is a plain parameter expression, like `sigma`).
- Linear model only: with σ(T), J would change between runs.
- Feel++ export paths: keep `--wd` short (one directory per run).

## Known issues

1. **Magnet names that are not valid identifiers** (2026-12-01). The
   Bitters magnet `M9Bitters-newBi08` of M9_A230801_00 gives parameters and
   symbols such as `M9Bitters-newBi08_Tinit` (27 parameters, 47
   expressions), which Feel++ reads as a subtraction: the first run fails
   compiling its expressions. Single-magnet setups are not affected; any
   assembly with such a name is (commissioning too). Workaround used for
   the M9 run: replace the name by `M9Bitters_newBi08` in every text file
   of the setup (and rename `M9Bitters-newBi08.yaml`) after the `setup`
   stage and before `mesh`. Proper fix upstream:
   [magnet_name_identifiers.md](magnet_name_identifiers.md).
2. **CPU binding of side-by-side runs** (fixed 2026-12-01). Open MPI 5 binds
   each rank to a core by default; independent `mpirun -np 1` runs started
   together (`--jobs`, Tw_input campaigns) were all bound to core 0 and its
   hyperthread, running at 15-30 % of a CPU each. Both
   `fem_inductance_matrix.py` and `numerical_commissioning.py` now pass
   `--bind-to none`.
3. **Expression compilation** (handled). Feel++ compiles each expression
   into a library on first use (~300 for these setups, tens of minutes per
   fresh run). `run` solves the first element alone and shares its
   libraries with the others through `--exprs-cache`.

## Results

- **M23072801 alone** (calcul22, 2026-12-01, `thmag_hcurl` linear, air box
  `--air 8 6`): L_H = 2.316886e-3 H (magnettools 2.3199e-3 H, −0.13 %; the
  linear commissioning gave the same 2.31689e-3 H from 2W/I²). Element
  matrix within −0.23 % … 0.00 % of `M9_A230801_00_inductances.csv`
  (self −0.03 % … −0.23 %, growing towards the outer helices, as expected
  from the truncated air box); helix pairs within −0.21 %. Checks:
  asymmetry 2.6e-10, `Σ_b Λ_ab = 2W` to 1.6e-14, SPD, max coupling 0.907.
- **M9_A230801_00** (calcul22, 2026-12-01, same model, 16 elements, setup
  renamed `M9Bitters_newBi08`, see Known issues 1; 24 min, of which the
  first run compiled 1041 expressions):

  | | FE | magnettools | diff |
  |---|---|---|---|
  | L_H | 2.319407e-3 H | 2.319900e-3 H | −0.02 % |
  | L_B | 1.852769e-2 H | 1.858053e-2 H | −0.28 % |
  | M_HB | 2.687218e-3 H | 2.691998e-3 H | −0.18 % |

  Element matrix: helix–helix −0.05 % … 0.00 %, helix–Bitter −0.35 % …
  −0.12 %, Bitter–Bitter −0.40 % … −0.16 %; helix pairs within −0.40 %.
  The insert block is +0.08 % (up to +0.19 %) above the insert-alone run:
  the air box, scaled on the assembly, is larger relative to the insert,
  which supports the truncation explanation for both cases. L_B is within
  the measured 1.76–1.96e-2 H (120 Hz Archive) and confirms that the
  `circuits.json` hand value 1.254e-2 H is wrong. Checks: asymmetry
  3.4e-8, `Σ_b Λ_ab = 2W` to 1.7e-14, SPD, max coupling 0.907.
