# Simulation results: run bundles for local disk, S3 and the MagnetDB dashboard

Drafted 2026-12-10, revised the same day after checking the storage design in
magnetdb-duckdb-demo, then aligned with the dashboard page and the numerical
commissioning plans there (section "Consumers in magnetdb-duckdb-demo").
Status: design, not implemented; open decisions at the end.

## Goal

Store each simulation as a self-contained **run bundle** that:

- can be browsed on local disk like the operational records
  (`<root>/<assembly>/<experiment>/`), with `<root>` configurable
  (default `~/LNCMIG-Data/magnet-scipy`);
- can be uploaded unchanged to S3 (rustfs);
- maps directly onto a row of `simulation_results` in the MagnetDB DuckDB
  (admin import), so a future dashboard in magnetdb-duckdb-demo can list,
  plot and compare simulations, and launch new ones.

## Context

### magnet-scipy today

- `EnhancedPlottingManager.create_plots_from_simulation_result`
  (`cli_plotting_integration.py:26-63`) both plots and saves: output is
  `--save_results <path>`, else `<config>.npz` next to the config, else
  `simulation_results.npz` in the cwd. Saving cannot run without the
  plotting path.
- `ResultsFileManager.save_results` (`plotting_core.py:437`) writes flat keys
  `<circuit_id>_<quantity>` and pickled `metadata` / `analytics` dicts
  (`allow_pickle=True` on load).
- `ResultsFileManager.load_results` recovers the circuit id with
  `key.split("_")[0]` (`plotting_core.py:482`): `M9Bitters_18MW_current` is
  loaded as circuit `M9Bitters`, quantity `18MW_current` (checked on
  `examples/M9_M23072801_C9_insert_spikes/circuits-240804-091254.npz`).
  `viewer.load_run` is not affected (it keys on the `_current` suffix).
- Assembly and experiment are not in the circuit JSON. The campaign builder
  writes them in `provenance.json` next to it (`"assembly": "M9_A230801_00"`,
  `"runs": {"2024.08.04 - 09:12:54": {"pupitre": "srv-data-install/M9/…"}}`,
  DuckDB file + sha256).
- Readers of `.npz`: `ResultsFileManager.load_results` (reached through
  `coupled_plotting.py:282`), `viewer.load_run`, `tests/test_viewer.py`,
  `examples/M9_M23072801/benchmark/build_summary.py`,
  `benchmarks/archive_metrics.py`; 145 `.npz` files under `examples/`; the M2
  student project (submodule).

### Decisions already taken elsewhere

- **magnetdb-duckdb-demo, Q10 / option F (2026-11-25)** —
  `plans/PLAN_duckdb_master_control_plane.md` ("Simulation runs and meshes"),
  `plans/PLAN_digital_twin_schema.md` (L5):
  - job state (owner, server, status, logs) in Postgres;
  - kept results in DuckDB `simulation_results`, primary key `uid` (UUID
    created with the run), columns `kind` (`ode` for magnet-scipy),
    `target_type`, `target_name`, `experiment_id`, `overview_filename`,
    `config_id`, `method`, `model`, `inputs`, `metrics`, `metadata`,
    `output_object` → `storage_objects(bucket, key, size, sha256, content_type)`;
  - files in rustfs (replaces MinIO);
  - exploratory runs are not shared; an admin imports a run worth keeping
    (`write_results`); stores are linked by `uid` and names, never by a
    Postgres integer id;
  - a running job holds no DuckDB connection (single writer); results are
    written in one short transaction at import;
  - S3 key convention: reuse `rustfs/magnetfs` and python_magnetrun
    Stream 4.7, not a second one.
- **python_magnetrun Stream 4.7** (`prompts/parquet-save-load.plan.md`):
  records saved as Parquet with pyarrow (D8), metadata schema v1 with
  `schema_version`, `t` column (no timestamp column, D3), units as strings in
  field metadata (D1), `category` per field (D2), S3 layer outside the library
  (D7). The S3 key convention for records is still open (Q1).
- **magnetdb-duckdb-demo A33** `to_duckdb/setup_simulation.py`: Feel++
  setup from DuckDB writing `setup.json` with UUID, descriptors, provenance,
  geometry fingerprint.
- **python_magnetdb** (previous stack): `simulations` row + tar archives in
  S3 keyed by sha256 (`StorageAttachment.raw_upload`).
- **magnetdb-duckdb-demo track B step 6**: ODE config builder producing
  magnet-scipy inputs from DuckDB (to write; magnet-scipy side in
  [ode_config_from_magnetdb.md](ode_config_from_magnetdb.md)).

### Consumers in magnetdb-duckdb-demo (checked 2026-12-10)

- **Dashboard page** `apps/dashboards/magnetdb/plans/PLAN_simulation_results.md`
  (awaiting approval): read-only `/simulation-results` page that scans
  `<root>/<assembly>/<experiment>/<uid>/`, shows `run.json`, plots
  `result.parquet` against the measured data that it reads itself from the
  experiment's overview records (its option b), with events and residuals.
  It needs from this plan:
  - steps 3–5 (`write_bundle` / `load_bundle`, `run_simulation`, viewer
    reading bundles) and one real bundle (C9);
  - **time 0** of the simulation in `run.json` (its open question 1);
  - **circuit → DB magnet and supply group** in `run.json` (its open
    question 2), because circuit ids are not always DB magnet names
    (`M9Bitters_18MW` is a geometry name, the DB magnet is
    `M9Bitters-newBi08`);
  - the experiment folder = `operationaldata.name` (pupitre name without
    extension), as in §2;
  - root resolved with the same chain as §5, reading the
    `"magnet_scipy"` key through `python_magnetrun.data_dirs.load_data_dirs_json`;
  - it does not list old `.npz` files (D8).
- **Numerical commissioning pipeline** `plans/PLAN_numerical_commissioning_pipeline.md`:
  FEM bundles under `~/LNCMIG-Data/commissioning/<target>/<cooling>/<hcorrelation>/<friction>/<uid>/`,
  "same shape as magnet-scipy's manifest": `schema_version`, `uid`,
  `setup_uid`, `kind: "fem"`, `target`, `inputs`, `metrics`,
  `provenance.versions` (dict per package), `status` / `run.log`;
  `result.parquet` with `<magnet>/<quantity>` columns, `unit` and `category`
  field metadata, `source_type`. Root: `COMMISSIONING_RESULTS_DIR` >
  `data_dirs.json["commissioning"]` > default. Field names here should stay
  in step with it.
- **Roadmap** `plans/ROADMAP_goals_2026-12.md`: goal 5 "magnet-scipy ODE
  model + viewer" 2027-04-05 → 05-14 (viewer page deployed); goal 2 merges
  the magnet-scipy branch `magnetdb-duckdb-package` into `claude_cleanup`
  2027-01-18 → 01-29.

## Design

### 1. Identity: one `uid` per run

A run is identified by a UUID (`uid`) created when it starts, or passed in by
the caller (the dashboard worker creates it with the Postgres job). It is
`simulation_results.uid`. Assembly, experiment and label are fields of the
manifest, not the identity: names change (msite → assembly, M8 assembly
rename), labels collide, experiments are re-run, and S3 keys are immutable.

### 2. Layout

```
<root>/<assembly>/<experiment>/<uid>/
    result.parquet
    run.json
    config.json
    run.log
```

- `<root>`: local results directory (section 5). The same relative key is used
  under the S3 bucket prefix.
- `<assembly>`: MagnetDB assembly name (`M9_A230801_00`), or the magnet name
  for a single-magnet run.
- `<experiment>`: pupitre record name without extension
  (`2024.08.04 - 09:12:54`), so the directory matches
  `srv-data-install/M9/2024.08.04 - 09:12:54.txt`. Only for browsing: the
  experiment identity is in `run.json`. Runs without an experiment go under
  `synthetic/` (D3).
- `<uid>/`: the unit that is uploaded, imported, deleted.

### 3. `result.parquet`

Written with pyarrow, following the Stream 4.7 conventions so one reader can
serve records and simulations:

- column `t` [s] (float64), then one column per circuit and quantity, named
  `<circuit_id>/<quantity>` (`M23072801/current`, `M9Bitters_18MW/voltage`).
  `/` never occurs in a circuit id; it plays the role of the TDMS
  `group/channel` key, and the circuit id is the field `category` (4.7 D2);
- field metadata: `unit` (`A`, `V`, `W`, `Ohm`, `K`, …), `category`;
- file metadata: `schema_version`, `source_type = "magnet-scipy"`, `uid`;
  everything else goes in `run.json`;
- compression zstd.

DuckDB can then read it in place, locally or in S3, column by column:
`read_parquet('s3://<bucket>/magnet-scipy/M9_A230801_00/**/result.parquet')`.

### 4. `run.json` manifest

Mirrors `simulation_results`, so `write_results` is a plain mapping:

```json
{
  "schema_version": 1,
  "uid": "…",
  "kind": "ode",
  "label": "LSODA_rtol1e-06",
  "target": {"type": "assembly", "name": "M9_A230801_00"},
  "experiment": {"id": 1234, "pupitre": "M9/2024.08.04 - 09:12:54.txt",
                 "overview": ["M9_Overview_240804-0912"],
                 "window_utc": ["2024-08-04 07:13:01.147018", "2024-08-04 11:20:55"],
                 "signals": "overview"},
  "circuits": {
    "M23072801":      {"magnet": "M23072801",         "group": "GR1"},
    "M9Bitters_18MW": {"magnet": "M9Bitters-newBi08", "group": "GR2"}
  },
  "method": "LSODA", "solver": {"rtol": 1e-6, "atol": …, "dt": …},
  "model": {"strategy": "…", "cooling": "…"},
  "inputs": {"<name>": {"path": "…", "sha256": "…", "db_id": …}},
  "metrics": {"M23072801": {"current": {"rms": …, "mae": …}}},
  "provenance": {"db": "magnetdb-2026-11-05.duckdb", "db_sha256": "…",
                 "versions": {"magnet_scipy": "<version>"}, "git_sha": "…",
                 "command": "…"},
  "started_at": "…", "finished_at": "…", "status": "finished"
}
```

- Replaces the pickled `metadata` / `analytics`.
- `experiment.window_utc`: start and end of the simulated window, naive UTC,
  as in `provenance.json`. Its start is the simulation's t = 0 (it is **not**
  the overview record's `t0`). The dashboard needs it to place the measured
  series and the events; without it the page shows the simulation only.
- `experiment.signals`: `overview` or `pupitre` (the campaign's
  `signals_from`), so a reader knows which measured channels the run was
  compared with (C8 is pupitre-only).
- `circuits`: circuit id → DB magnet name and supply group at the time of
  the run; key order = circuit order in the simulation. It gives the circuit
  ids explicitly (no parsing of column names) and links a circuit to the DB
  magnet even when its id is a geometry name (`M9Bitters_18MW`). `magnet`
  is the DB name as it is when the run is written (before or after the
  rename of
  [PLAN_magnet_name_identifiers.md](../../magnetdb-duckdb-demo/plans/PLAN_magnet_name_identifiers.md));
  `magnet` or `group` may be `null` when unknown (synthetic runs, hand-made
  configs), and readers then fall back to matching the circuit id.
- `provenance.versions`: dict per package, same shape as the FEM manifest of
  the numerical commissioning pipeline.
- `inputs`: every input file with its sha256, plus the DuckDB id when the
  config came from the DB (A33-style). Inputs are referenced, not copied
  (D6).
- Field names reuse `setup.json` (A33) where they overlap, so FEM and ODE
  runs share one provenance shape.

`config.json` is the resolved circuit config that was simulated (paths made
relative to the bundle or recorded with their sha256 in `inputs`).

### 5. Local root

New module `magnet_scipy/data_dirs.py`, same resolution chain as
`python_magnetrun/data_dirs.py` (python_magnetrun is not a dependency, so it
is copied, not imported):

```
MAGNET_SCIPY_RESULTS_DIR                         (env var)
> ~/.config/python_magnetrun/data_dirs.json["magnet_scipy"]
> ~/LNCMIG-Data/magnet-scipy                      (default)
```

The value is the full results directory, like the python_magnetrun keys; `~`
is expanded (D1). This root is the area for exploratory runs: nothing in it
is shared until a run is imported.

### 6. S3 stays outside magnet-scipy

magnet-scipy writes bundles to a local directory only. Uploading to rustfs,
the `storage_objects` row and the `simulation_results` row are done by the
pipeline (dashboard worker or admin import), as in python_magnetrun D7. No
boto3 / s3fs dependency. Readers take a path; reading from `s3://` later can
go through pyarrow / DuckDB without changing the bundle.

### 7. Python entry point

The dashboard worker needs to call magnet-scipy without the CLI and without
plotting:

```python
def run_simulation(config: dict | Path, out_dir: Path, uid: str | None = None,
                   **solver_options) -> dict:
    """Run one simulation and write its bundle to ``out_dir``; return run.json."""
```

- Saving moves out of `EnhancedPlottingManager` into a `write_bundle(...)`
  function; the CLI calls `run_simulation` then plots.
- `out_dir` is given by the caller (worker scratch directory) or built from
  the root and the manifest (`<root>/<assembly>/<experiment>/<uid>`).
- Status `failed` + `run.log` are written when the solver fails, so the
  worker can attach the log to the job.
- No DuckDB access inside the run: the config is built beforehand (track B
  step 6), magnet-scipy only reads files.

### 8. Where assembly and experiment come from (CLI)

`--assembly` / `--experiment` / `--label` / `--uid` > optional top-level
`"assembly"` / `"experiment"` keys in the circuit JSON (written by
`build_M23072801_campaign.py` and by the future DuckDB config builder) >
`provenance.json` next to the config > `synthetic/`.

The other `run.json` fields come from the same places:

- `experiment.window_utc`, `experiment.signals`: `provenance.json` already
  holds `window_utc` and `signals_from` per run (`build_M23072801_campaign.py:455`);
  the DuckDB config builder writes them in the case's `provenance.json` too.
- `circuits[*].group`: the campaign builder knows it (`active_groups`, one
  `_GR<n>` input set per circuit); the DuckDB config builder gets it from the
  housing wiring at the run's time.
- `circuits[*].magnet`: written next to each circuit in the circuit JSON
  (optional key `"magnet"`) by both builders, which pick it from the
  assembly's magnets by role (insert ↔ H supply, Bitters ↔ B supply). For
  configs built from the DB the circuit id is the magnet name.

`--save_results <path>` keeps its meaning and its `.npz` output until the
next major version (deprecation warning when used), so the M2 student
workflow does not change.

### 9. Readers and compatibility

- `load_bundle(path) -> (ProcessedResults, manifest)`: path to a `<uid>/`
  directory or to its `result.parquet`. Writer and reader live in a module
  that imports neither matplotlib nor the solvers (e.g.
  `magnet_scipy/results_io.py`), so the dashboard can import them alone.
- `viewer.load_run` accepts a bundle or an `.npz` (by suffix / directory);
  `compare` works across both. For `.npz` it loads with `allow_pickle=False`
  and skips keys that hold object arrays: it needs only the float arrays,
  never `metadata` / `analytics`. Checked 2026-12-10 on the 14 `.npz` under
  `examples/` (not counting `.tgz`): 12 load unchanged; `examples/M19/2circuits.res.npz`
  and `M9_M9Bitters_18MW.res.npz` (older format) store `None` as object
  scalars for `<cid>_reference`, `_error`, `_Kp/_Ki/_Kd` and fail unless those
  keys are skipped.
- `viewer.load_events` and `viewer.register_zoom_cursor` are used by the
  dashboard page: keep them public with their current signatures.
- `ResultsFileManager.load_results` keeps reading `.npz`; its circuit-id split
  is fixed (circuit ids from the `_current` keys, as in the viewer).
- `build_summary.py`, `archive_metrics.py`: switch when touched; old `.npz`
  files are not converted.
- `pyarrow` becomes a dependency.

## Plan

1. Test reproducing the `M9Bitters_18MW` split in `load_results`, then fix →
   verify: pytest.
2. `data_dirs.py` + tests (env var / JSON key / default) → verify: pytest.
3. Bundle writer and reader (`write_bundle`, `load_bundle`) in a module
   without matplotlib: Parquet schema, `run.json` with `window_utc`,
   `signals` and the `circuits` map, round-trip tests on a two-circuit result
   with an `_` in a circuit id → verify: pytest; DuckDB `read_parquet` on
   the file; the module imports without matplotlib.
4. `run_simulation` entry point; saving moved out of the plotting manager;
   CLI flags `--assembly/--experiment/--label/--uid` → verify: run
   `examples/M9_M23072801_C9_insert_spikes/circuits-240804-091254.json`,
   bundle under `<root>/M9_A230801_00/2024.08.04 - 09:12:54/<uid>/`; the
   `.npz` path still works with `--save_results`.
5. Viewer reads bundles; `.npz` loaded with `allow_pickle=False`, object
   keys skipped → verify: `test_viewer.py` + a bundle case + the two
   `examples/M19/*.res.npz` files.
6. Campaign builder writes `assembly` / `experiment` into each circuit JSON
   and `magnet` per circuit; `run_simulation` copies `window_utc`,
   `signals_from` and the groups from `provenance.json` into `run.json` →
   verify: the C9 bundle has `window_utc[0] = 2024-08-04 07:13:01.147018`
   and `M23072801 → GR1`, `M9Bitters_18MW → GR2`. This C9 bundle is the
   one the dashboard plan uses for its final check.
7. Docs (layout, config key, manifest schema) and a note for the M2 student.
8. In magnetdb-duckdb-demo, separate plans there:
   `apps/dashboards/magnetdb/plans/PLAN_simulation_results.md` (page,
   waits for steps 3–6), then `write_results` for `kind = ode` from
   `run.json` and the upload of the bundle (to write).

Timing: steps 1–6 before the dashboard page work and well before roadmap
goal 5 (2027-04-05). Check for conflicts with the `magnetdb-duckdb-package`
branch before it merges into `claude_cleanup` (goal 2, 2027-01-18): it
touches the examples and the campaign scripts.

## Open decisions

- **D1 config file.** Proposed: new key `"magnet_scipy"` in
  `~/.config/python_magnetrun/data_dirs.json` (one file for all LNCMI tools),
  value = full results directory. Alternative: own
  `~/.config/magnet_scipy/data_dirs.json`. The dashboard page and the
  numerical commissioning pipeline (key `"commissioning"`) already assume
  the proposed option: choosing the alternative means revising both.
- **D3 no experiment.** Proposed: `<root>/<assembly>/synthetic/<uid>/`.
- **D5 housing level.** Proposed: none (an assembly is in one housing at a
  time; the housing is in `run.json`). To revisit with the S3 key decision
  below.
- **D6 inputs.** Proposed: referenced with sha256 (and DB ids), not copied.
  Copy only if a kept run must be reproducible without the original files.
- **D7 S3 key convention.** To decide once for records and simulations, in
  magnetdb-duckdb-demo together with python_magnetrun 4.7 Q1. This plan
  assumes the bucket key is `magnet-scipy/<relative path of the bundle>`.
- **D8 `--save_results`.** Proposed: keep `.npz` output with a deprecation
  warning; alternative: write a bundle when the path has no `.npz` suffix.
