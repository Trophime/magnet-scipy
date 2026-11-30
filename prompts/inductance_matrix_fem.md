# Inductance matrix of an assembly from Feel++ (magnetsetup + magnetworkflows)

Plan drafted 2026-11-23. Goal: compute the self/mutual inductance matrix of a
magnet assembly (Insert, Bitter inner, Bitter outer, …) with the Axi cfpdes
magnetostatic model, and write it in the packed format that
`CoupledRLCircuitsPID` in magnet-scipy reads (`mutual_inductances`,
`numpy.triu_indices(N, k=1)` order).

Repos involved:

- `python_magnetsetup`: problem definition (templates, model entry, json generation).
- `python_magnetworkflows`: driver (run the N cases, assemble the matrix).
- `magnet-scipy`: consumer only.

## Approach

### Why not "turn magnets into air"

Copper and air both have μ = μ₀, so the problem is linear. Removing a magnet is the
same as zeroing its source term. Keep **one mesh and one material set** and switch
the magnetic source per magnet with a parameter `on_<mname>`. The mesh then stays
the same between runs, so mesh changes add no noise to M.

### Flux linkage instead of energy differences

With the Axi unknown φ = r·A_θ and the existing `J_θ = −σU/(2πr)`, the
linkage of circuit j in the field of circuit i is

```
Λ_ij = ∫_Ωj A_θ⁽ⁱ⁾ J_θ⁽ʲ⁾ 2πr dr dz = ∫_Ωj −φ⁽ⁱ⁾ σ U / r  dr dz
M_ij = Λ_ij / (I_i · I_j)
```

- One run with only `on_i = 1` gives the whole column i, so C runs give the full
  circuit matrix (see "Number of runs").
  The energy method needs C(C+1)/2 runs, and each mutual comes from a small
  difference of large energies.
- `U` stays unmasked in the measure, so circuit j's J weights the integral even
  when its source is switched off.
- Free checks: M_ij = M_ji. With all sources on, Σ_ij Λ_ij = 2·`MagneticEnergy`
  (the existing measure is already ½∫A·J over `part_electric`).

### Number of runs

Computed from the composition of the assembly, never hard-coded: the
`!<Assembly>` YAML lists its `magnets`; each `!<Insert>` contributes its
`helices` (n_H), each `!<Bitters>` its `!<Bitter>` coils (n_B), each
`!<Supras>` its `!<Supra>` (1 each, or one per double pancake / pancake /
tape depending on `detail`).

- C = number of magnets (one `on_<mname>` switch each): **C runs** give the
  circuit matrix, plus the rectangular `M[element, circuit]` from
  per-element `Linkage` stats (no extra run).
- The full element matrix needs one switch per element: K = Σ n_H + Σ n_B
  + Σ n_S runs.
- The energy method needs C(C+1)/2 (circuit) or K(K+1)/2 (element) runs.
- Example M9_A230801_00: C = 2, K = 14 + 2 = 16.
- Supras: the source is the imposed current density `Js` (Axi and 3D); the
  switch multiplies it like any other source. In this checkout the setup
  does not write `Js` yet (`create_params_supra` /
  `create_materials_supra` TODOs, `supra.py:214-221`).
- **The elements depend on the geometry** (`setup.json` → `geometry`):
  - Axi: helices, Bitter coils, Supra parts (rings are insulators, no
    current leads).
  - 3D: the rings and current leads of an insert conduct, so they are
    elements too (`rings`, `currentleads` in the YAML), unless lumped with
    a helix. The switch stays on the magnetic source (`on · J`); J comes
    from the unswitched electric solve, where the same current flows in
    all the helices of an insert (series, constraint on the lead current).
    So 3D also gives the K×K matrix in K runs. Resistances and voltages
    come from voltage probes (`R = ΔV/I` tap to tap), not from `PowerH/I²`
    as in Axi, so the matrix rows needed for the taps are per probe
    segment.
- **Integrals in cylindrical coordinates** (Axi): the measure is `dr dz`, so
  volume integrals carry `2πr` explicitly; the expression depends on the
  unknown (φ = r·A_θ for `mag`/`thmag`, A_θ for `*_hcurl`). Table in
  [inductance_matrix_fem_script.md](inductance_matrix_fem_script.md).

The driver computes C and K from the YAMLs and the setup geometry, prints
the run plan before solving, and checks the count against the switches
found in the json.

### What already exists (python_magnetsetup, `templates/cfpdes/Axi/mag`)

- J is built from the loop-voltage field `U` read from `$cfgdir/U.h5`
  (`conductor-linear-static.mustache`), so the electric solve is already decoupled.
- The magnetic model is one per magnet: `magnetic_Conductor_{prefix}Insert`
  (`jsonmodel.create_models_insert`). That is the right place for a per-magnet switch.
- Markers are prefixed per magnet in an assembly (`{mname}_H{i}`, `{mname}_B{j}`).
- `Stats_Current` integrates `−σU/(2π)/x/N_%1%` per marker, which should be the
  current per turn. **Check what `N_%1%` holds before using it for I_j.**

### Problems found in the existing code

- In `mag`, the stats entries (T, Power, PowerH, Current) declare
  `"physic": "heat"`. `create_json` writes a stat only if its physic appears in
  `PostProcess`, so they are silently dropped. New stats must declare `"magnetic"`.
- `assembly_setup` merges `mpost["Current"]` and `mpost["Power"]` into one union of
  `part_electric`, so the per-magnet grouping is lost. The linkage stats need their
  own per-magnet entry, in the same shape as `power_data`
  (`{"name": mname, "magnet_parts": part_electric}`).

## Plan

### A. python_magnetsetup: new model `mag_inductance` (Axi)

1. **Templates.** Copy `templates/cfpdes/Axi/mag` to `templates/cfpdes/Axi/mag_inductance`.
   - `magnetic-conductor.mustache`:
     `"f":"on_{{mname}}*materials_j_th*x*x:on_{{mname}}:materials_j_th:x"`.
   - New `stats_Linkage.mustache` (`"physic": "magnetic"`):
     ```
     "Linkage_{{name}}": { "type":"integrate",
         "expr":"-magnetic_phi*materials_sigma*materials_U/x:magnetic_phi:materials_sigma:materials_U:x",
         "markers": {{magnet_parts}} }
     ```
     Optionally also add a per-marker variant (`Linkage_%1%`, `index1` over
     `part_electric`) for the per-helix rectangular matrix (see Decision 2).
   - Current per magnet: a `Current_{{name}}` stat in `"physic": "magnetic"`,
     based on `stats_Current`, once the `N_%1%` semantics are confirmed.
   - Keep `MagneticEnergy` for the Σ Λ = 2W check.

   → verify: generated json is valid; every `on_<mname>` named in a model also
   appears in `Parameters`.

2. **Model entry.** Register `mag_inductance` in `magnetsetup.json` (Axi/cfpdes),
   with `physic: ["magnetic"]` and stats `Linkage` (+ `Current`) declared as
   `"physic": "magnetic"`.

3. **Generators.**
   - `create_models_insert` / `create_models_bitter`: pass `mname` into the
     `magnetic-conductor` entry data. The existing templates ignore the extra key,
     so `mag`, `thmag`, … are unchanged.
   - `create_params_insert` / `create_params_bitter`: when the model is
     `mag_inductance`, add `{"name": f"on_{mname}", "value": "1"}`.
   - `insert_setup` / `bitter_setup`: add `mpost["Linkage"] = [{"name": mname,
     "magnet_parts": part_electric}]`. Leave the `Current`/`Power` merge alone.
   - NumPy-style docstrings on every function touched.

   → verify: `setup` on an existing assembly (M9 / M10 site, Insert + 2 Bitters)
   with `--model mag_inductance` writes a json with C switches and C `Linkage_*`
   stats (C from the assembly YAML, 3 here), and runs with Feel++ unchanged
   except for the new measures.

4. **Regression check.** Generate `mag` and `thmag` for the same assembly before and
   after the change and diff the jsons. → verify: identical.

### B. python_magnetworkflows: driver `inductance.py`

5. **Inputs.**
   - The `mag_inductance` cfg/json from step 3.
   - A `U.h5` in which **every magnet carries a known nonzero current**. See
     Decision 1 for where it comes from.

6. **Runs.** For i in magnets:
   - Copy the json with `Parameters.on_k = δ_ik` and a distinct output
     `directory`, following how `solver.py` copies the json per iteration.
   - Solve with the cfpdes toolbox, the same way `solver.py` builds `f`.
   - Read `magnetic.measures/values.csv` and collect `Linkage_<mname>` and
     `Current_<mname>` for all magnets.

   No target or error loop, and no cooling: the problem is linear and solved once.

7. **Assembly and checks.**
   - `M_ij = Λ_ij / (I_i I_j)`.
   - Report the asymmetry `|M_ij − M_ji| / √(M_ii M_jj)`, then symmetrize.
   - SPD check (`eigvalsh`), `k_ij < 1`.
   - Optional 4th run with all sources on: `Σ Λ = 2·MagneticEnergy`.
   - Output JSON: `circuits`, full `M`, `inductances` (diagonal) and
     `mutual_inductances` (packed, `numpy.triu_indices(N, k=1)`). magnet-scipy
     can then load it with no conversion.

   → verify: unit test on synthetic `values.csv` files (no Feel++ needed) for the
   assembly, the packing order and the checks.

8. **CLI.** `python -m python_magnetworkflows.inductance <cfg> --wd … --out M.json`.

### C. Validation (physics)

9. **Analytic comparison.** For the same assembly, compare L_ii and M_ij with
   `magnettools` (`Inductance()`, `Mutuel()` via
   `python_magnetapi/inductances.py`). A few % difference is expected from the
   J distribution (slits, 1/r).
10. **Air-box convergence.** `A = 0` on `Infty` at a finite distance confines the
    flux and lowers L. Repeat with the outer boundary at 2× and 4× the current
    radius until L_ii changes by less than 0.5 %.
11. **Dependence on the J state.** Compare M from an isothermal U and from a
    converged thmagel U at nominal current. This tells whether a single matrix
    is enough for magnet-scipy or whether L varies with the operating point.

## Decisions needed

1. **Where U.h5 comes from.**
   - *Converged commissioning output* (recommended first): realistic σ(T)
     J distribution, and I_j is known from the targets.
   - *Isothermal U at T0*: simpler and reproducible. **Open:** how the initial
     `U.h5` of an assembly case is generated today. Only `U_{marker}`
     parameters are computed in `insert.py` / `bitter.py`, and `solver.py` only
     copies an existing file.
2. **Granularity.**
   - *Per power-supply circuit* (Insert / Bitters): what `CoupledRLCircuitsPID` needs.
   - *Also per helix / helix pair* (rectangular `M[helix, circuit]`): what
     element voltages need. Same runs, extra stats only.
3. **New model `mag_inductance` or a flag on `mag`.** Recommended: a new model, so
   `mag` users see no change.
4. **Driver location.** magnetworkflows (recommended: it already drives Feel++ runs)
   or a magnetsetup CLI subcommand.
5. **3D / `mag_hcurl`.** Out of scope here. The same switch + linkage idea
   applies, with `∫ A·J dV` (no 2πr) and J from the unswitched electric
   solve (same current in all the helices of an insert). Prerequisites in
   this checkout: no 3D magnetic model (`thmag`/`thmagel` entries empty in
   `magnetsetup.json`), and the insert lead condition uses one shared `V0`
   parameter, so the current of each circuit can't be imposed separately.

## Later option: single run

magnetsetup could emit N magnetic unknowns in one cfpdes
(`"equations": ["magnetic_<m1>", …]`), each driven by one magnet's J, which gives
the whole matrix in one solve. Worth it only if the run count matters (3D,
parametric studies).

## Out of scope (noticed, not changed)

- `python_magnetworkflows/export.py:202-208` computes
  `M = (W − ½ΣLI²)/ΠI`, which is only valid for exactly 2 circuits. It also needs
  the user-supplied `inductance` in `--mdata` (default 0, so M is silently skipped).
- `python_magnetapi/inductances.py`: `env` and `config_data` are undefined in the
  `mtype == "magnet"` branch, and the f-strings in the prints are missing their
  `f` prefix.
- `mag` stats declared with `"physic": "heat"` (dropped, see above).
