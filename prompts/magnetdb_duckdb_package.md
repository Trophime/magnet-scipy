# Use the magnetdb_duckdb package

Status: done 2026-12-07, branch `magnetdb-duckdb-package` (from `claude_cleanup`
`8ca21ec`).

## Why

Since 2026-12-05 (magnetdb-duckdb-demo, branch `package-layout`) the modules of
`to_duckdb/` are the installable package `magnetdb_duckdb`
(`to_duckdb/src/magnetdb_duckdb/`). `examples/numerical_commissioning.py` put
`to_duckdb/` and `to_duckdb/demos/` on `sys.path` and imported from there, so its
`select` and `setup` stages failed, and `numerical_commissioning_sweep.sh` with them.

| Before | Now |
|---|---|
| `populate._RECORDS_BASE`, `populate._SRV_SUBDIR` | `magnetdb_duckdb.populate` |
| `setup_simulation.setup_simulation` | `magnetdb_duckdb.setup_simulation` |
| `magnet_first_signatures._compress` | `magnetdb_duckdb.cli_helpers.compress_regimes` |

## Decisions

- No fallback to the old flat layout: the Python that runs `select` and `setup`
  needs the package (the magnetdb-duckdb-demo venv has it).
- `magnetdb_duckdb` is not a dependency of magnet-scipy; only this example uses it.
- `--duckdb-demo` is kept; it only says where to look for the newest DB file.
- The SQL of the other scripts (`magnet_hydraulics.py`,
  `build_M23072801_campaign.py`) needs no change.

## Checks

- `tests/test_numerical_commissioning_db.py`, skipped without `magnetdb_duckdb`. Run it with:

  ```bash
  ~/github/magnetdb-duckdb-demo/.venv/bin/python -m pytest -o addopts= tests
  ```

- M23072801 on `magnetdb-2026-11-16-m8hybrid.duckdb`: `select` finds the same
  experiment, signature and plateaux as the earlier `~/runs/M23072801`
  (`2023.09.11 - 13:42:44`); `setup` (thmag_hcurl, gradHZ, 31 kA) gives the same
  geometry fingerprint and file list. Mesh and Feel++ run not repeated.

## Not done

`build_M23072801_campaign.py` does not correct the pigbrother drift (0.173 %,
about 27 s over the 4.3 h of C9). Correcting it changes the C0–C9 reference
cases, and the two newest DB files (2026-11-16) do not hold
`sync_info.pupitre_lags` yet: separate plan.
