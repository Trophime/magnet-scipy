# Inductance matrix of an assembly from Feel++: standalone script

Drafted 2026-11-30. A script-only variant of
[inductance_matrix_fem.md](inductance_matrix_fem.md): no change to the
python_magnetsetup templates and no new python_magnetworkflows driver. It
works on the setup that `examples/numerical_commissioning.py --stages
setup,mesh` already writes for an assembly. It edits copies of the json and
reuses `python_magnetworkflows.solver` to build `U.h5` and the cfpdes toolbox.

## What the existing setup already gives

- **J is set by a cell-wise field, not by the solve.** The conductor
  materials define `U = meshes_cfpdes_fields_U` (`Pdh0`, from
  `$cfgdir/U.h5`) and `j_th = -sigma*U/2/pi/x`. `solver.init_field`
  ([solver.py:63](../../python_magnetworkflows/python_magnetworkflows/solver.py))
  builds `U.h5` from the json parameters `U_<marker>`, so setting a
  marker's `U_` to 0 switches that marker's source off.
- **`U_<marker>` reproduces the setup current.** python_magnetsetup
  computes it analytically from `I0` (insert.py:602-616, bitter.py:405-422),
  so a switched-on element carries the setup current of its magnet
  (cross-check: the linear single-magnet commissioning run gave
  L_H = 2.3169 mH against 2.3199 mH from magnettools).
- **Markers per element** (`prefix = "<mname>_"` in an assembly, empty for a
  single magnet):
  - helix i: material `Conductor_<prefix>H<i>`, markers `<prefix>H<i>_Cu<j>`;
  - Bitter part b (e.g. `M9_Bi`, `M9_Be`): material `Conductor_<prefix><b>`,
    markers `<prefix><b>_B<j>`.
- **Energy.** `PostProcess.magnetic.Measures.Statistics.MagneticEnergy`
  integrates `-pi*A*sigma*U/(2pi)` = ½∫A·J 2πr dr dz over every conductor
  of the assembly (`{{part_electric}}`) →
  `magnetic.measures/values.csv`, `Statistics_MagneticEnergy_integrate`.
- **Magnetostatics is linear** (μ = μ₀ everywhere). With the linear model
  (no `--nonlinear`), σ is constant, so the heat solve has no effect on A.
- **Current workflow limits** (no change needed for this script):
  `export.py` gives L for one magnet in `--mdata`, and M only for exactly 2
  magnets with user-supplied `inductance`; `validate_magnet_config` rejects
  a zero current.

## What the benchmarks consume

`examples/M9_M23072801/M9_A230801_00_inductances.csv` (elements H1…H14, B1,
B2, plus `_labels.csv`), `_pairs.csv` (H1H2…H13H14, B1, B2) and
`_summary.csv` (Helix, Bitter). Pairs and summary are block sums of the
element matrix (H1H2 = L₁ + L₂ + 2M₁₂ = 3.539e-6 ✓).
`benchmarks/tap_residuals.py` and `archive_metrics.py` read `_pairs.csv`.
So **compute the element matrix once, then derive pairs and circuits by
block sums**, and write the same CSV formats so the FE and magnettools
matrices can be swapped directly.

## Number of runs

The run count is computed from the composition of the target, never
hard-coded. The script reads it from the geometry YAMLs written by `setup`
(`<wd>/setup/geometries/`): an `!<Assembly>` lists its `magnets`; a single
magnet target is one of them.

| Magnet | Elements (one source switch each) | Read from |
|---|---|---|
| `!<Insert>` | one per helix: n_H | `helices` |
| `!<Bitters>` | one per Bitter coil: n_B | `magnets` (`!<Bitter>`) |
| `!<Supras>` | per `!<Supra>`: 1 if `detail` is None, else the number of double pancakes / pancakes / tapes | `magnets`, `detail` |

Current leads are not elements: python_magnetsetup adds them only in 3D.

- K = Σ n_H + Σ n_B + Σ n_S elements; C = number of magnets (circuits).
- Method B (linkage): **K runs** for the element matrix (+1 all-on check).
  The circuit matrix and the helix-pair matrix are block sums of it, with
  no extra runs. C runs if only the circuit matrix is wanted.
- Method A (energy): K(K+1)/2 runs for the element matrix,
  C(C+1)/2 for the circuit matrix.

Example: M9_A230801_00 = M23072801 (14 helices) + M9Bitters-newBi08
(M9_newBi08, M9Be) → K = 16, C = 2 → method B 16 (+1) runs, method A 136
(element level) or 3 (circuit level).

The script prints this plan (elements, runs, estimated time) before
solving, and checks that every element maps to a non-empty set of
`U_<marker>` parameters in the json (the YAML count and the json grouping
must agree).

**Supras are blocked in Axi.** The Supra source is not set: `supra.py`
leaves the `Js = I0·Nturns/Area` update as an empty TODO (lines 214-221)
and creates no `U_` parameters for Supra markers, so a Supra carries no
current in `U.h5`. The element rule for Supras (one per `detail` part, or
one per Supra) is also to be confirmed.

## Methods

K = number of elements (see above), I_a = current of element a's magnet.

### A. Energy (no new Feel++ symbols)

- Run with only a on: `W_a = ½ L_a I_a²`.
- Run with a and b on: `M_ab = (W_ab − W_a − W_b) / (I_a I_b)`.
- K(K+1)/2 runs at element level, C(C+1)/2 at circuit level.
- Each mutual is a difference of energies, so it is accurate only to
  the solver tolerance × W.

### B. Flux linkage (recommended for elements)

`Λ_ab = ∫_Ωb A⁽ᵃ⁾ J_b 2πr dr dz = −∫_Ωb A⁽ᵃ⁾ σ U_b dr dz`,
`M_ab = Λ_ab / (I_a I_b)`. One run per element gives a whole column, so K
runs in total.

The source must be masked while the weight in the integral is not, so each
json copy needs a second field:

1. `Meshes.cfpdes.Fields.Uw = {"filename": "$cfgdir/Uw.h5", "basis": "Pdh0"}`;
   `init_field` builds it from parameters `Uw_<marker>` = the original
   `U_<marker>` (the loop matches `f"{field}_"`, so `U_` and `Uw_` don't
   collide).
2. Every conductor material: `"Uw": "meshes_cfpdes_fields_Uw:meshes_cfpdes_fields_Uw"`,
   the same pattern as `U`.
3. One stat per element in `PostProcess.magnetic.Measures.Statistics`:
   ```
   "Linkage_<label>": {"type": "integrate",
       "expr": "-magnetic_Atheta*materials_sigma*materials_Uw:magnetic_Atheta:materials_sigma:materials_Uw",
       "markers": [<markers of the element>]}
   ```
4. Run a: `U_<marker>` = 0 for every marker outside element a.

Free checks:
- symmetry `|M_ab − M_ba| / √(M_aa M_bb)`, then symmetrize;
- SPD (`eigvalsh`), coupling coefficients `k_ab < 1`;
- one extra all-on run: `½ Iᵀ M I` = `MagneticEnergy`;
- for each run, `½ Λ_aa` = `MagneticEnergy` of that run, which checks
  the new stat against the existing one.

## Script outline

`examples/fem_inductance_matrix.py` (magnet-scipy, next to
`numerical_commissioning.py`):

1. **Host side**: `numerical_commissioning.py --stages setup,mesh` on the
   assembly with `--model thmag_hcurl` (linear), currents = nominal values
   (only used to normalise). Reuses the tested setup, air box and partition.
2. **In the Feel++ image** (overlay venv), `mpirun -np NP python
   examples/fem_inductance_matrix.py <wd>/setup --out <prefix>`:
   - read `setup.json` → cfg/json; list the elements from the geometry
     YAMLs (see "Number of runs") and print the run plan; group the `U_`
     parameters into those elements through the `Conductor_*` materials and
     check both agree; label them H1…, B1… in the `_labels.csv` order, with
     magnet and part names;
   - for each element: copy the json (as `solver.solve` does per
     iteration), apply the edits above, `init_field(..., mesh=f.mesh())`,
     create the cfpdes toolbox, `solve()`, `exportResults()`, read
     `Linkage_*` from `magnetic.measures/values.csv`. Use a separate output
     directory per run so the csv files don't overwrite each other;
   - assemble M, run the checks, write `<prefix>_inductances.csv`,
     `_labels.csv`, `_pairs.csv` (helix pairs: same rule as magnettools),
     `_summary.csv`, and a json with `inductances` + packed
     `mutual_inductances` (`numpy.triu_indices(N, k=1)`) per circuit.
3. **Tests** (no Feel++): element count from YAML fixtures (Insert,
   Bitters, an Assembly of both; Supra rejected with a clear message until
   its Axi source exists), element grouping on a json fixture, the json
   edits, matrix assembly, block sums and packing order on synthetic
   `values.csv`.

## Validation

1. M23072801 alone: L_H against magnettools 2.3199e-3 H and the
   commissioning value 2.3169e-3 H.
2. M9_A230801_00: element matrix against `M9_A230801_00_inductances.csv`,
   circuits against the summary (L_B 1.8581e-2, M_HB 2.6920e-3 H).
   L_B is also confirmed by measurement (120 Hz Archive, 1.76–1.96e-2 H).
3. Air box: repeat with `--air` 2× and 4× larger until the L values change
   by < 0.5 %.
4. Method A at circuit level (C(C+1)/2 runs) as an independent check of the new
   `Linkage_*` stat.

## Decisions needed

1. **Granularity of the "circuit" output.** Per magnet (insert, Bitters:
   2×2 for M9, matching `circuits.json`) or per supply/part (Bi and Be
   separately)? The element matrix covers both; only the block sums differ.
2. **Model.** `thmag_hcurl` linear (tested in this pipeline, but solves heat
   for nothing) or `mag_hcurl` (magnetic only, untested here; check its
   stats and that `stage_mesh` adds the air box: it does for any model
   containing "mag").
3. **Supra elements.** One element per Supra, or one per `detail` part
   (double pancake / pancake / tape)? Needed once the Axi Supra source is
   implemented in python_magnetsetup.
4. **One process or one per run.** Rebuilding the toolbox K times in one
   Feel++ environment (as `solver.solve` does) or one `mpirun` per element
   (simpler, ~K × start-up cost).
5. **Where it lives.** A magnet-scipy example (fast, as here) or, once
   validated, the `inductance.py` driver of the
   [inductance_matrix_fem.md](inductance_matrix_fem.md) plan.

## Risks

- `meshes_cfpdes_fields_Uw` must be visible in material expressions as
  `meshes_cfpdes_fields_U` is. If it isn't, fall back to method A.
- J of an element with `U = 0`: the heat model sees no source there, which is
  fine for the linear model; don't use `--nonlinear` (σ(T) would make each
  run's J differ).
- Feel++ export paths: keep `--wd` short (one directory per run adds
  ~10 characters).
