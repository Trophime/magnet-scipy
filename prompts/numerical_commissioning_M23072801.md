# Numerical commissioning of M9_M23072801

How to reproduce the element resistances and the inductances of
M9_M23072801 (insert M23072801 + M9Bitters_18MW) with
`python_magnetworkflows`. Related plans:
[element_voltages.md](element_voltages.md) and
[inductance_csv_from_duckdb.md](inductance_csv_from_duckdb.md).

Repos involved (all under `~/github/`):

- `python_magnetapi`: CLI that builds the setup from magnetdb.
- `python_magnetsetup`: generates the Feel++ cfg and json from mustache
  templates.
- `python_magnetworkflows`: runs the commissioning
  (`python_magnetworkflows.commissioning`).

## What the workflow computes

### Resistances

[export.py:61-186](../../python_magnetworkflows/python_magnetworkflows/export.py)

- `R_part = PowerH_part / I²` [ohm], where `PowerH` is the Joule power
  integrated over the part. It is taken at the converged
  electro-thermal-hydraulic state, so R depends on the current I and the
  inlet temperature (self-heating is included).
- Helices are summed in consecutive pairs (H1+H2, H3+H4, …), giving
  `<prefix>R_H1H2[ohm] … R_H13H14[ohm]`. Bitter parts give
  `<prefix>R_<part>[ohm]`.
- **This is the Axi definition.** In 3D the resistances come from voltage
  probes instead: `R_k = (V(p_k) − V(p_k+1)) / I`, with V the solved
  electric potential at consecutive probe points, as the real voltage taps
  measure it. The segments are then tap to tap (they may include part of
  a ring or a lead), not one helix or one helix pair. python_magnetgeo has
  the `Probe` object (`type: voltage_taps`, `labels`, 3D `points`; the
  Insert/Bitters/Supras `probes` field), but python_magnetsetup doesn't
  write probe measures yet, and the `PowerH`-based export above is the only
  R computation in python_magnetworkflows.
- This is the column layout of `examples/M9_M23072801/R_14Helices.csv`
  and `R_M9Bitters_18MW.csv`. Those files hold 4 campaigns, one per
  inlet water temperature `Tw_input` (4, 10, 14 and 20 °C):
  - insert: 31000 → 1000 A in 1000 A steps (31 points);
  - Bitters: 33000 → 1000 A in 1000 A steps, plus a point at 100 A
    (34 points).
- The total `R[ohm]` and `Tw_input[C]` columns are added by a post-processing
  step that is not in the repo.

### Inductances

[export.py:198-208](../../python_magnetworkflows/python_magnetworkflows/export.py)

- These need a magnetic model (`thmag`, `thmag_hcurl`, `thmagel`, `mag`,
  …): the export reads `magnetic.measures/values.csv`.
- The template (`templates/cfpdes/Axi/<model>/json.mustache`) integrates
  `W = ½∫A·J` over the conductors (`Statistics_MagneticEnergy`).
- With one magnet in `--mdata`: `L = 2 W / I²` [H].
- With several magnets: `M = (W − ½ Σ Lᵢ Iᵢ²) / Π Iᵢ` [H]. Each `Lᵢ`
  must be given as `"inductance": Lᵢ` in that magnet's mdata entry. The
  formula is only correct for 2 magnets, which is the M9_M23072801 case.
- The output is one total L per magnet and one mutual M. There is **no
  element-wise matrix** (`H1H2…`, `B1`/`B2`). magnettools stays the source
  for `circuits-elements.json`.

## Experimental commissioning procedure

There is no standard procedure. A typical sequence on a new assembly:

1. **Calibration**, if the assembly contains a magnet used for the first
   time: a descending staircase, run up to a few thousand A. It gives the
   resistance per voltage tap versus `Tw_input` and the current of each
   magnet.
2. **Field profile**, one experiment per magnet: a linear ramp up to
   5000 A, then a plateau. It gives the relative positions of the magnets
   along Oz.
3. **Field factor**, one experiment per magnet: the current varies by
   ±1000 A around 5000 A. It gives the ratio of the field measured at the
   centre to the magnet current [T/A].
4. **Calibration** again, which may be partial when the magnet is very
   similar to a previous one.
5. Other tests may follow.

Commissioning experiments should be logged in EXPERIENCES_LOG (and the
`users` table) under the UserCode or UserName `MAINTENANCE` or
`Magnet Test`.

### What the records show for M9 (checked 2026-12-01)

- **Log labels.** `Data/EXPERIENCES_LOG.csv` (magnetdb-duckdb-demo) has
  only 6 such rows: `MAGNET TEST` in 2013, and `MAINTENANCE` or
  `MAINTENABCE` in 2017. Every first-day session of the two assemblies is
  logged as `EXPLOIT.`. That covers 2023.06.09 (M9_A230608_00, Bitters
  newBi08) and 2023.09.06 and 09.11 (M9_A230801_00). The `users` table
  keeps only the UserCode (acronym), not the UserName.
  - A filter on `MAINTENANCE` or `Magnet Test` selects no M9 run.
  - The usable filter is the Tech Staff set of
    `find_research_area_candidates.py`: `EXPLOIT.`, `*TEST*`, `MAINTEN*`.
    It is loose: `EXPLOIT.` covers 1109 sessions.
- **Field profile.** A ≈50 A/s ramp to 5000 A followed by a plateau
  appears only for the Bitters (2023.09.06 11:03:54 and 15:08:26). No
  clean equivalent was found for the insert.
- **Field factor.** The runs swing ±2 kA around 10 kA, not ±1 kA around
  5 kA:
  - Bitters 2023.06.09 13:14:00: 8, 10 and 12 kA, with 15 s plateaux;
  - insert 2023.09.11 10:51:44: 10 kA, then 8 kA with fast oscillations.
- **Calibration staircases.** The staircases that `select` picks
  (2023.06.09 13:48:53 and 2023.09.11 13:42:44) reach 24–28 kA and come
  last in the day, so they match step 4, not step 1. No low-current
  descending staircase was found on the first days of either assembly.
  For the resistance campaign, the high-current staircase is the one
  needed: it spans the current and `Tw_input` range of the R tables.

## Status of the toolchain (2026-11-24)

Goal: FE values of L_H, L_B and M_HB for **M9_A230801_00** (insert M23072801
+ Bitters `M9Bitters-newBi08`), to cross-check magnettools (2.3199e-3,
1.8581e-2, 2.6920e-3 H). The `circuits.json` hand values are no longer a
reference: the measurements exclude L_B = 1.254e-2. The DB Bitters
(`M9_Bi_18MW_08` + `M9_Be`) are the ones that were installed.

| Stage | Tool | Status |
|---|---|---|
| Setup | `python_magnetsetup.setup.setup()` from the DuckDB config | ✅ (2026-11-30) `setup_simulation.py` of magnetdb-duckdb-demo (`8ba3500`; `magnetdb_duckdb.setup_simulation` since 2026-12-05) on `magnetdb-2026-11-16-m8hybrid.duckdb` writes the M23072801 setup (thmag_hcurl, gradHZ). Older DBs (`magnetdb.duckdb`) lack `MAT_ISOLANT`. |
| CAD | Salome + HIFIMAGNET (`HIFIMAGNET_Cmd.py args:<yaml>,--axi,--air,8,6`) | ❌ Not needed for Axi (see Mesh). The 9.14 image's plugin is written for python_magnetgeo 0.4.0 (`MSite`, plain `yaml.load`) and fails on the 1.0.x YAMLs (`Profile` tag); its launcher ignores `PYTHONPATH`. |
| Mesh | `python -m python_magnetgmsh.cli <yaml> --mesh [--air 8 6]` | ✅ (2026-11-30) CAD + mesh with the gmsh API, Axi only, in the Feel++ image with an overlay venv (gmsh 4.15.2, local python_magnetgeo 1.0.2 and python_magnetgmsh). M23072801 with air: 4.5 s. Writes `<yaml>-Axi_withAir.msh`, the name the cfg expects. |
| Partition, solve | `feelpp_mesh_partitioner`, `feelpp_toolbox_coefficientformpdes` | ✅ **`~/singularity/feelpp-v0.112.0-trixie.sif`** (Feel++ 0.112.0-1), built from `python_magnetworkflows/singularity/Dockerfile.feelpp-trixie` (commit `1ea081a`, same content as `feelpp-trixie.def`) with Docker, then `singularity build <sif> docker-daemon://feelpp-trixie:0.112.0`. `singularity build --fakeroot` fails: no `/etc/subuid` entry. Smoke test passes: `--version`, Python imports, `mpirun -np 2`, and the cfpdes cases `laplace/l-shape` (steady, 9 s) and `heat/thermo2d` (transient, about 3 s per step). Set the output with `--repository.prefix=<dir>`: `FEELPP_REPOSITORY` is ignored, and the default is `~/feelppdb`. The old `feelpp-v0.111.0-preview.12-noble.sif` hangs at start-up (`--version` > 120 s). `magnetsetup.json` still names `feelpp-v0.110.2-ubuntu-20.04.sif`. |
| Commissioning | `python -m python_magnetworkflows.commissioning` | ✅ (2026-11-30) Insert, 31 kA, `mean` cooling, linear and nonlinear, 1 and 4 ranks, with these fixes: (1) overlay venv for the Feel++ image (no pandas, scipy, iapws, natsort, python_magnetcooling, python_magnetworkflows in it; python_magnetcooling must be python_magnetworkflows' submodule, `f50519e`); (2) channel `Flux` statistics restricted to the solid side (Feel++ evaluates internal faces on one side only, Air side gave −57 MW against 5 MW): python_magnetsetup `fix/feelpp-internal-faces`; (3) `Or`/`Oz` probes optional (`initPostProcess` failed on coarse air near the axis) and python_magnetgmsh air box / `--refine-axis` (`fix/axi-mesh`); (4) parallel runs: `fppc.load()` re-partitions, so `U.h5` from `init_field` was scrambled on 4 ranks: python_magnetworkflows `fix/parallel-init-field`. Keep `--wd` short (EnsightGold `sprintf` overflow at ~250-character paths); results land in `setup/feelppdb/<dir>/np_N/` (the segfault at Feel++ shutdown is fixed in python_magnetworkflows `6600106`). Linear: L_H = 2.3169 mH (magnettools 2.3199), R −22 % vs `R_14Helices.csv` (no σ(T)). Nonlinear: current error ×0.74 per iteration; warm-started from the previous U, `--eps 1e-3` converges in 6 iterations (~22 min, np=1). With `mean` cooling (Tin 17.5 °C, one h = 36.9 kW/m²/K), Rtot = 16.93 mΩ, +24 % vs `R_14Helices.csv` at 31 kA / 20 °C (13.66 mΩ); the error grows inwards (H13H14 −2 %, H1H2 +65 %), mean T 244 °C in H1H2, max 494 °C: the inner helices overheat. `R_14Helices.csv` matches the 2023.09.11 taps within 2 % in total at ~28 kA, so the model, not the reference, is off. The hot spot is the H1 mid-plane (wall ~440 °C at 15 MW/m² with h = 36.9 kW/m²/K; σ(T) feedback ×2.5, α·Q0·t/2 = 0.6 h). With `--fuzzy M23072801=1.5` (h = 54.3 kW/m²/K, 12 iterations from the fuzzy 1.0 U): Rtot = 14.55 mΩ, +6.5 %; H1H2 +21 % (mean 139 °C, max 257 °C) down to H13H14 −9 %. A uniform factor leaves the radial trend: per-channel cooling (`gradH`) is the next check. 4 ranks are not faster than 1: a fixed ~11 s per Newton step, outside assembly (which scales) and the linear solver, is repeated on every rank (cause not found). |
| Inputs | flow params, currents, Tin | ✅ `M23072801-flow_params.json`, `M9Bitters_18MW-flow_params.json` in `examples/M9_M23072801/`. Inlet water temperature: the `Tw_*` parameters and `Tw_*.csv` of the setup (290.671 K, hard-coded in python_magnetsetup `jsonmodel.py`); `Tinit` is only the solid's initial temperature. |

### Pipeline script

[examples/numerical_commissioning.py](../examples/numerical_commissioning.py)
(Axi only): stages `select`, `flow`, `setup`, `venv`, `mesh`, `run`. Run it
with the `magnetdb-duckdb-demo` venv.

- `select`: a magnet is commissioned in its first assembly
  (`assemblies.commissioned_at`; `assembly_magnets.commissioned_at` is empty
  in the 2026-11-16 DB). Its experiments are scanned in time order for a
  descending staircase of plateaux in the magnet current (`IH`/`IB`).
  Signatures stored in `overview_records` are all empty, so they are computed
  from the pupitre files. Found: M23072801 `2023.09.11 - 13:42:44` in
  M9_A230801_00, `(PU)4(PD)20…`, 26 982 → 15 A; M9Bitters-newBi08
  `2023.06.09 - 13:48:53` in M9_A230608_00, `(PU)3(PD)20…`, 20 619 → 28 A.
  The steps last 5–6 s, so `--min-plateau-s` is 3 s.
- `flow` on those runs only: insert Imax 27 061 A (campaign fit 27 066 A),
  Fmax +4 %, Pmax −6 % vs the 24-run fit. The Bitters commissioning stops
  at 24.4 kA, below the pump saturation: Imax must be given (`--imax`).

Order of work:

1. ~~Feel++ smoke test: make a solver run in a container.~~ Done
   (2026-11-24, image above).
2. Insert-only setup from DuckDB, then CAD and mesh, checking each output.
3. One commissioning step on the insert → L_H.
4. Bitters-only → L_B; site with both `inductance` set → M; air-box check
   (larger `--air`).

Open decisions: bind-mount the local repos or rebuild the images (Feel++:
Singularity, with the trixie image above); `setup_simulation.py` in
the `magnetdb_duckdb` package.

## Plan

1. **Setup** (geometry, mesh and cfg), via python_magnetapi:
   ```bash
   python -m python_magnetapi.cli --https setup --mtype site --name M9_M23072801 \
     --method cfpdes --static --geometry Axi --model thmag_hcurl --cooling gradHZ \
     --current 31000 33000 --wd <dir>
   ```
   - `thelec` is enough for R only; L needs a magnetic model.
   - For L_H and L_B, also make separate `--mtype magnet` setups for
     M23072801 and M9Bitters_18MW (see risk 3).
   - Run the CAD and mesh commands printed by `setup_cmds`. Magnetic models
     add an air box (`--air,8,6`).
   - Without the magnetdb server, build the setup from duckdb instead (see
     "Setup from duckdb instead of python_magnetapi" below).

   → verify: the cfg loads, and the json `Parameters` contain `U_*`,
   `N_*` and `Area_*` for every part.

2. **Resistance campaign**: one commissioning run per magnet and per
   inlet temperature:
   ```bash
   python -m python_magnetworkflows.commissioning --wd <dir> \
     --mdata '{"M23072801":{"value":31000,"step":1000,"stepmax":31,"type":"helix",
               "filter":"M23072801_","flow":"M23072801-flow_params.json"}}' \
     <cfg> --cooling gradHZ --heatcorrelation Montgomery --friction Constant --eps 1e-3
   ```
   - Do the same for the Bitters (`"type":"bitter"`, value 33000).
   - Two step modes: either `"step"`/`"stepmax"`, which starts at `value`
     and decreases by `step` until the current is ≤ 0 or `stepmax` steps are
     done, or an explicit `"steplist":[…]`. With two magnets, the run stops
     as soon as either magnet's list runs out.
   - Outputs: `measures_I=…A.csv` per step, a global `measures.csv`, and
     `<magnet>_<key>.measures/values.csv`.

   → verify: R columns are named as in `R_14Helices.csv` and
   `R_M9Bitters_18MW.csv`; values at 31000 A, Tw_input = 4 °C, are within a
   few % of the existing files.

   **Alternative: `python_magnetworkflows.run commissioning`**
   ([run.py](../../python_magnetworkflows/python_magnetworkflows/run.py)).
   It is a driver, not a solver: it writes `<basedir>/run_commissioning.sh`
   with one `mpiexec … python -m python_magnetworkflows.commissioning` line
   per (cooling, heat correlation, friction), runs it with `sh`, then
   deletes it.
   ```bash
   python -m python_magnetworkflows.run commissioning \
     --cfgfile <basedir>/gradHZ/<name>-cfpdes-thmag_hcurl-Axi-sim.cfg \
     --mdata '{"M23072801":{…}}' --np 4 \
     --coolings gradHZ --hcorrelations Montgomery --frictions Constant
   ```
   Conditions:
   - **Layout.** `basedir` is the parent of the cfg's directory. For each
     entry of `--coolings`, the same cfg filename must exist in
     `<basedir>/<cooling>/`, as in `examples/HLTEST.sh`. A plain
     `setup` writes into `--wd` directly, so move or copy the setup into
     `<basedir>/gradHZ/`.
   - **cfg is edited in place** with perl:
     - `mesh.filename=` becomes `<mesh>_p<np>.json`, so the mesh must
       already be partitioned for exactly `--np` parts (even `_p1.json` for
       `--np 1`).
     - `directory=` becomes `<d0>/<d1>/<cooling>/<hcorr>/<friction>`, so
       Feel++ results are separated per combination. The template's
       `directory={{method}}-{{model}}-…/{{name}}` has the required 2
       components.
   - **Options not forwarded.** It only passes `--mdata`, `--reloadcfg`,
     `--cooling`, `--heatcorrelation`, `--friction`, `--itermax` (default
     100), `--eps` and `--heatTol` (when given; otherwise the workflow
     defaults `1e-3` and `1e-2` apply) and `--debug`. `--wd` is not passed.
   - **Output location.** `commissioning` writes `measures*.csv` and
     `*.measures/` to the current directory (no `--wd`). Every combination
     run by one `run` call therefore writes into the directory `run` was
     launched from and overwrites the previous one. Only the per-combination
     logs (`<basedir>/<cooling>/commissioning_<cooling>_<hcorr>_<friction>.log`)
     stay separate. Use one combination per call, launched from the
     directory where the results should go.
   - **Relative `flow` paths** in mdata resolve against that same launch
     directory. Use absolute paths.
   - **Coolings without "H".** `mean` and `grad` always run with
     Montgomery/Constant, whatever `--hcorrelations`/`--frictions` say.
     `gradHZH` is passed to the workflow as `gradHZ`.
   - **No Tw_input sweep.** Each inlet temperature is still a separate call.
   - **Errors don't stop it.** The script separates commands with `;`, so
     a failed combination does not stop the rest, and `check=True` only
     sees the exit code of the last command.
   - `-bind-to core` is MPICH (hydra) syntax. Check that it is accepted by
     the `mpiexec` inside the Feel++ image.

   Conclusion: it is usable for one combination per call and saves the cfg
   edits, but gives no gain over calling `commissioning` directly. Prefer the direct call unless you need to sweep cooling
   models.

3. **Inductances**: one current step is enough (linear magnetostatics, no
   ferromagnetic materials):
   - insert-only setup, insert in mdata → `L[H]` = L_H;
   - Bitters-only setup, Bitters in mdata → `L[H]` = L_B;
   - site setup, both magnets in mdata with `"inductance"` set → `M[H]` =
     M_HB.

   → verify: compare with `circuits.json` (`0.002315`, `0.01254`,
   `M = 0.001965` H) and with the magnettools `OUT_summary.csv`
   (`L_H = 2.3199e-3`, `L_B = 1.8581e-2`, `M_HB = 2.6920e-3` for
   M9_A230801_00). The FE values tell which side of the open +48 % L_B /
   +37 % M_HB gap ([inductance_csv_from_duckdb.md](inductance_csv_from_duckdb.md),
   step 3) is right for M9Bitters_18MW.

4. **Rebuild the R tables**: concatenate the `measures.csv` files of each
   campaign into `R_*.csv` (`I[A]`, element R columns, total `R[ohm]`,
   `Tw_input[C]`).

   → verify: a diff against the existing files in `examples/M9_M23072801/`.

## Risks / known issues

1. **`commissioning_setup` is broken**
   ([python_magnetsetup/setup.py:713](../../python_magnetsetup/python_magnetsetup/setup.py)).
   It writes into `commissioning_setup[...]`, which is the function itself,
   instead of `commissiong_data`, so it always returns `{}`. It also reads
   `args.frictions` where the test uses `args.friction`.
2. **Stale workflow commands.** `setup_cmds` and `commissioning_cmds`
   (setup.py:795-796 and 993-998) build commands with `--current` and
   `--flow_params`, which the workflow no longer accepts (it now takes
   `--mdata`), and with an empty `mdata`. Run the commissioning by hand as in
   step 2. The `run commissioning` line from `commissioning_cmds` cannot
   parse anyway, for three reasons:
   - it adds an extra positional cfg after `commissioning`;
   - it passes `--mdata {}` and `--coolings ['gradHZ']` as Python reprs, not
     JSON and space-separated values;
   - it is wrapped in `mpirun -np NP`, although `run` itself already calls
     `mpiexec`.
3. **Single-magnet L in a site cfg.** `L = 2W/I²` applies whenever mdata has
   one entry. In a site cfg, the other magnet keeps whatever `U_*` the json
   holds. `validate_magnet_config` rejects `value: 0`, so the other current
   can't be set to zero through mdata. Use magnet-only setups.
4. **Air-box truncation.** A = 0 on the outer boundary, so L depends a
   little on the air-box size (`--air,8,6`).
5. **Where Tw_input is set** (resolved 2026-11-30). In the `Tw_*`
   parameters (or the `Tw` column of `Tw_*.csv`) of the json model: see
   the Inputs row. `Tinit` is only the initial temperature of the solid.
6. **Bitter part names containing "H"** break the helix pairing in
   `exportResults`, which parses `int(name.split("H", 1)[1])`. `M9_Be` and
   `M9_Bi` are safe.

## Setup from duckdb instead of python_magnetapi

Found by reading the code on 2026-11-23; not run.

### Why python_magnetapi can't just switch to duckdb

python_magnetapi never touches postgres: it is a REST client for the
magnetdb server. `setup`
([cli/commands/setup.py:157-212](../../python_magnetapi/python_magnetapi/cli/commands/setup.py))
does four things:

1. creates a `simulation` object through the API;
2. calls `/api/simulations/{id}/run_setup`;
3. polls until the server is done;
4. downloads the setup tgz.

The server, which sits on postgres, is what runs python_magnetsetup. Using
duckdb therefore means replacing what the server does, not the database
driver.

### Options

**A. Local setup from duckdb (recommended).** `magnetdb-duckdb-demo`
already does most of this for hoop stress, in
[stress_map.py](../../magnetdb-duckdb-demo/to_duckdb/src/magnetdb_duckdb/stress_map.py):

- `load_assembly_config_from_duckdb` returns the per-magnet config. Its
  docstring says it is "ready for magnet_setup()".
- `prepare_geometry_directory` writes `data/geometries/<assembly>.yaml` and
  the part YAMLs, rebuilt from `parts.geometry_data`.
- An `appenv` points at that directory, built the same way as in
  `load_magnettools`.

The remaining step is to call
`python_magnetsetup.setup.setup(env, args, {"name": assembly, "magnets": [...]}, jsonfile, currents)`
instead of `assembly_setup`.

- Its `session` argument is passed down but never used, so no database
  connection is needed.
- `currents` is `{magnet_name: {"value": I, ...}}` [A].
- `args` needs `method`, `time`, `geom`, `model`, `cooling`, `nonlinear`,
  `wd`, `debug` and `verbose`.

Then run the CAD and mesh commands from `setup_cmds`, and the commissioning
as in the Plan above.

This is now `magnetdb_duckdb.setup_simulation`, built like
`export_inductance_matrix.py`: open the DB `read_only=True`, run the setup
in a temporary directory, copy the result to `--wd`, and clean up in
`finally`.

**B. A duckdb backend inside python_magnetapi.** Not worth it. `run_setup`
happens on the server, so the client would end up re-implementing option A
behind the API's interface.

**C. Kept results stored in duckdb.** Revised 2026-11-25:
[PLAN_digital_twin_schema.md](../../magnetdb-duckdb-demo/plans/PLAN_digital_twin_schema.md)
(section L5, phase 7) now plans a `simulation_results` table, keyed by the
run's UUID, instead of `simulations` / `simulation_currents`. The job state
(owner, server, status) stays in Postgres, and the setup comes from A
([PLAN_setup_simulation.md](../../magnetdb-duckdb-demo/to_duckdb/plans/PLAN_setup_simulation.md)).
Exploratory runs are not saved; an admin imports the results of a run worth
keeping. See "Simulation runs and meshes" in
[PLAN_duckdb_master_control_plane.md](../../magnetdb-duckdb-demo/plans/PLAN_duckdb_master_control_plane.md).
A running job never holds a DuckDB connection.

### Caveats for A

- **Untested path.** Only `assembly_setup` has been run on this geometry
  tree, for magnettools. The full `setup()` also needs the Feel++
  templates, the material properties in the config, and the generic
  material json copies (`conductor`, `insulator`). Expect some fixes.
- **Bitter set mismatch.** The DB assembly uses `M9Bitters-newBi08`, while
  `circuits.json` and `R_M9Bitters_18MW.csv` use M9Bitters_18MW. This is
  the same mismatch behind the +48 % L_B gap in
  [inductance_csv_from_duckdb.md](inductance_csv_from_duckdb.md), step 3.
  A setup from duckdb uses the DB's Bitters, so settle this before trying to
  reproduce `R_M9Bitters_18MW.csv`.
- **Flow params.** duckdb stores them per run in
  `overview_records.flow_params` (JSON). Otherwise use the json files in
  `examples/M9_M23072801/`. The workflow needs a file path in mdata, so
  extract them to a file.
- **Results.** There is no table to write the results back to until C
  exists. They stay as CSV files, next to the setup's `setup.json` (UUID,
  inputs, versions), so they can be imported later.

## Restoring the commissioning pipeline

Found by reading the code on 2026-11-23; nothing has been run. No test
exercises a commissioning run (`tests/test_import.py` only imports the
module).

The current state:

- **Works, on reading:** `python_magnetworkflows.commissioning`, which runs
  the current steps and exports R and L/M.
- **Broken:** the glue that drives it, in python_magnetsetup and in
  python_magnetworkflows' `run.py`.
- **Not wired in:** nothing calls `commissioning_setup` or
  `commissioning_cmds`. The python_magnetapi CLI has no commissioning
  subcommand, and no `--friction`/`--hcorrelation` options. python_magnetapi
  also carries its own copy of python_magnetsetup
  (`python_magnetapi/python_magnetsetup/`) with the same bugs.

Steps:

1. **Fix `commissioning_setup`**
   ([setup.py:650-722](../../python_magnetsetup/python_magnetsetup/setup.py)).
   - Store results in `commissiong_data` instead of `commissioning_setup`
     (the function itself). Today it always returns `{}`.
   - Use one attribute name, `friction` or `frictions`, for the friction
     option. The code currently reads both.
   - Write `<wd>/<cooling>/<cfg>`, the layout `run.py` expects, instead of
     `<wd>/<cooling>/<friction>/<hcorr>`. Heat correlation and friction are
     options of the solver run, not of the setup, as long as the templates
     don't depend on them (to check).

2. **Fix the generated "Workflow" commands** in `setup_cmds` and
   `commissioning_cmds` (setup.py:795-796 and 973-998).
   - Build `--mdata` as JSON (`json.dumps`) from the currents: type,
     filter, absolute flow-params path, and `steplist` or `step`/`stepmax`.
     Today they pass `--current`/`--flow_params`, which no longer exist, or
     an empty `{}`.
   - Give `--coolings`, `--hcorrelations` and `--frictions` as
     space-separated values, not Python list reprs.
   - Drop the extra positional cfg after `commissioning`.
   - Don't wrap `run` in `mpirun`, since it already calls `mpiexec`; pass
     `--np` instead.
   - Don't rely on `key.split("/")` to recover cooling/friction/correlation
     from a wd path.

3. **Wire it into a CLI.** Either add a python_magnetapi
   `setup --commissioning` option with `--friction`, `--hcorrelation` and
   the step settings, or add a python_magnetsetup entry point. Then sync
   python_magnetapi's copy of python_magnetsetup.

4. **Fix `run.py`**
   ([run.py](../../python_magnetworkflows/python_magnetworkflows/run.py)).
   - ✅ Forward `--eps` and `--heatTol` (only when given, so the workflow
     defaults still apply otherwise); tests in `tests/test_run.py`.
   - Pass a separate `--wd` per combination (for example
     `<basedir>/<cooling>/<hcorr>/<friction>`), so `measures*.csv` and the
     `*.measures/` folders stop overwriting each other.
   - Make a failed combination stop the script (`set -e`, or check each
     command).
   - Check that the image's `mpiexec` accepts `-bind-to core`.

5. **Harden `commissioning.py`**
   ([commissioning.py:214-228](../../python_magnetworkflows/python_magnetworkflows/commissioning.py)).
   - Validate that each magnet has either `steplist` or `step` + `stepmax`.
     Today a missing `step` gives a `KeyError` after the first solve.
   - Record Tw_input in `measures.csv`. Done on the magnet-scipy side
     (2026-11-30): `examples/numerical_commissioning.py` adds a
     `Tw_input[C]` column after each run.

6. **Add the missing post-processing** that turns `measures.csv` into
   `R_*.csv` (`I[A]`, R per element, total `R[ohm]`, `Tw_input[C]`). It is not
   in any repo.

7. **Test.**
   - A regression test on a small case (the HLTEST setup,
     `examples/HLTEST.sh`).
   - The M23072801 check: reproduce `R_14Helices.csv` and
     `R_M9Bitters_18MW.csv` at 31000 A, Tw_input = 4 °C.

Steps 1–3 only matter if the setup is to generate commissioning runs
automatically. For M23072801 alone, step 4 (or calling `commissioning`
directly) plus steps 5–6 are enough.

## Inputs on hand

- Flow params: `examples/M9_M23072801/M23072801-flow_params.json`,
  `M9Bitters_18MW-flow_params.json`.
- Magnet description:
  `~/github/hifimagnet-projects/magnetdb.json/M23072801.json`.

## Out of scope

- Implementing the restore steps above. They belong in python_magnetsetup,
  python_magnetapi and python_magnetworkflows, not in magnet-scipy.
- An element-wise inductance matrix from FE.
