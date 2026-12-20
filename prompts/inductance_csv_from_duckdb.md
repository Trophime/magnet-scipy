# Inductance matrix CSV from the duckdb demo

Follow-up to [element_voltages.md](element_voltages.md). magnet-scipy's
element mode needs the site inductance matrix written by
`magnettools.inductances.compute_inductance_matrix` (1-based labels `H<i>`,
`B<i>`, `S<i>`, [H]), and, for an insert wired as helix pairs, its paired
version from `pair_tube_inductances` (`H1H2, H3H4, …`). No such CSV exists
yet for M9_M23072801. This plan produces it
from `magnetdb-duckdb-demo`, reusing the DB → magnettools chain that the hoop
stress pipeline already uses.

Work happens in `~/github/magnetdb-duckdb-demo/to_duckdb/`. magnet-scipy only
consumes the resulting CSV. Since 2026-12-05 the modules named here are in the
`magnetdb_duckdb` package (`to_duckdb/src/magnetdb_duckdb/`).

## What already exists

Hoop stress builds magnettools objects from a DB assembly in three calls
([compute_hoop_stats.py](../../magnetdb-duckdb-demo/to_duckdb/src/magnetdb_duckdb/compute_hoop_stats.py),
same sequence in `stress_map._load_assembly`):

```python
housing, magnet_configs = load_assembly_config_from_duckdb(assembly_name, db_path, con=con)
assembly_config = {"name": assembly_name,
                   "magnets": [cfg for _name, cfg, _geo in magnet_configs]}
tmpdir = prepare_geometry_directory(assembly_name, assembly_config, db_path, con=con)
Tubes, Helices, OHelices, BMagnets, UMagnets, Shims = load_magnettools(assembly_config, tmpdir)
# … finally: shutil.rmtree(tmpdir, ignore_errors=True)
```

The magnettools objects are exactly the inputs of
`compute_inductance_matrix(Tubes, Helices, BMagnets, UMagnets, csvfile=…)`,
which also writes `<stem>_summary.csv` (`L_H`, `L_B`, `L_S`, `M_HB`, `M_HS`,
`M_BS`). `pair_tube_inductances(result, csvfile=…)` then sums consecutive
tubes into pairs from that result (`M_pairs = Pᵀ M_tubes P`, no new
`Mutual` call). The CLI equivalent is
`python -m magnettools.inductances <site>.d --pair-tubes --csv OUT.csv`,
which writes `OUT_pairs.csv`.

`build_part_column_map(assembly_name, db_path, con=con)`
([compute_hoop_stats.py](../../magnetdb-duckdb-demo/to_duckdb/src/magnetdb_duckdb/compute_hoop_stats.py))
returns `{H1_fast: part_name, B1_fast: …}`. Parts are ordered by magnet
`commissioned_at DESC`, then `rank`, which is the same order
`load_assembly_config_from_duckdb` uses.

## Risks to check first

- **Positional ordering.** magnet-scipy matches by name when every element
  id of a circuit is a CSV label. That covers the insert, whose paired labels
  `H1H2…` are the `R_H1H2[ohm]…` ids. Otherwise it maps the k-th
  `R_<id>[ohm]` column to `<group><k+1>`, which is the case for the Bitters
  (`M9_Be`/`M9_Bi` ↔ `B1`/`B2`). The count check catches a wrong number of
  Bitters, but not a swap. Group totals (`L_B`, `M_HB`, …) are invariant
  under such swaps, so the summary cross-check won't catch it either.
  → write the label ↔ part-name sidecar (step 2) and check the B rows by
  hand against the `R_M9Bitters_18MW.csv` column order.
- **One H label per part?** `Hi` is one per Tube. The hoop code assumes
  one helix part per Tube (`stress_map.py:781`). Compare `len(Tubes)` with
  the number of helix parts from `build_part_column_map`, and likewise
  `len(BMagnets)` with the Bitter parts. A mismatch means magnettools
  splits differently from the DB parts; stop and look. Pairing also needs
  an even `len(Tubes)` (14 for M23072801), and the consecutive pairs
  (1+2, 3+4, …) must be the DB's `H1H2 … H13H14` sections.
  *Found (2026-11-23):* `python_magnetsetup` splits each Bitter part into
  one `BitterMagnet` per axial turn group, giving 6 sections for the 2 M9
  parts. `compute_inductance_matrix` now sums the sections of each stack
  (`mt.create_Bstack`), so there is one `B<i>` row per Bitter magnet
  (my-magnettools `196b580`, branch `trixie-update`). With that change,
  M9_A230801_00 gives 14 `H` rows and 2 `B` rows, and the sidecar is
  written.
- **Assembly content.** `load_assembly_config_from_duckdb` returns all
  magnets of the assembly, commissioned or not. Check that the M9_M23072801
  assembly holds only the insert and the M9 Bitters.
- **magnettools version.** `magnettools.inductances` came with
  `my-magnettools` 27c6652 (2026-10-12) and has been released since v1.2.3.
  `pair_tube_inductances` came with d4b4816 (2026-11-09), which is in no tag
  yet. Import `pair_tube_inductances` from `magnettools.inductances`; if it
  is missing, stop with a message naming the commit needed. The old
  `magnettools.Mutual` fallback is dropped, since it has no pairing.
  The duckdb dev container builds on `magnettools-db:trixie-1.2.6`, which
  has no `pair_tube_inductances`; `ghcr.io/feelpp/magnettools-db:1.2.6-4-amd64`
  has it. Labels differ too: 1.2.6 writes `H_0`/`B_0`, later versions write
  `H1`/`B1`. The export script accepts both.
- **Stale demo.** `demos/test-hoopstress.py` calls
  `compute_hoop_stress_history(site_name=…)`, but the parameter is now
  `assembly_name`. Don't copy it as a template.

## Plan

0. **Find the assembly.** Query `assemblies` / `assembly_magnets` for the
   name pairing M23072801 with M9Bitters_18MW (the demo DB uses `M9_%`
   names). Print each magnet's type and its parts in rank order.
   → verify: exactly one insert + one Bitter magnet; helix part count = 14
   helices; note how they group into the 7 resistance elements `H1H2…`.

1. **Script `export_inductance_matrix.py`** (package `magnetdb_duckdb`):
   - CLI: `--assembly NAME --db PATH --csv OUT.csv [--pair-tubes]
     [--geometries DIR] [--quiet]`, with `--pair-tubes` named as in the
     magnettools CLI.
   - Body: the three-call chain above, then
     `compute_inductance_matrix(..., csvfile=OUT, verbose=not quiet)`, and
     with `--pair-tubes`, `pair_tube_inductances(result,
     csvfile=OUT_pairs.csv, verbose=not quiet)`.
     Clean up tmpdir in `finally`. Open the DB `read_only=True`, since
     nothing is written.
   - Print `len(Tubes)`, `len(BMagnets)`, `len(UMagnets)`.
   - NumPy docstrings; PEP 8 names.
   → verify: running on M9_M23072801 with `--pair-tubes` writes `OUT.csv`,
   `OUT_pairs.csv` and `OUT_summary.csv`; both matrices are symmetric with
   eigenvalues > 0; the sum of the H block of `OUT_pairs.csv` equals `L_H`.

2. **Label sidecar `<stem>_labels.csv`**: columns `label, magnet, part`,
   built from `build_part_column_map`, remapping `H1_fast → H1`,
   `B1_fast → B1`, `Supra1_fast → S1`. With `--pair-tubes`, also write one
   row per pair label (`H1H2`, with both part names in `part`, separated by
   `;`). If the H/B/S counts differ from
   `len(Tubes)/len(BMagnets)/len(UMagnets)`, warn and write no sidecar
   (risk 2).
   → verify: by hand, the pair rows match the DB sections `H1H2 … H13H14`
   and the B rows match the `R_M9Bitters_18MW.csv` column order.

3. **Cross-check against the current magnet-scipy config.**
   `examples/M9_M23072801/circuits.json` has `L = 0.002315` (insert),
   `0.01254` (Bitters), `M = 0.001965` [H]. Compare with `L_H`, `L_B`,
   `M_HB` from `OUT_summary.csv`.
   → verify: agreement to about 1e-3 relative. If it doesn't agree, find out
   where the json values came from (other geometry or version) before going
   further.
   *Found (2026-11-23), M9_A230801_00:* `L_H = 2.3199e-3` (+0.2 %),
   `L_B = 1.8581e-2` (+48 %), `M_HB = 2.6920e-3` (+37 %). The insert
   agrees; the Bitters don't. `circuits.json` names `M9Bitters_18MW` and the
   DB has `M9Bitters-newBi08`, so check whether the Bitter set differs.
   *Resolved (2026-11-24):* the hand values were wrong for the Bitters.
   - A `.d` built from the `ana.py` objects of M9_A230801_00 gives the same
     L_H, L_B, M_HB with the C++ `Inductances` executable as with Python.
   - No `.d` in hifimagnet-projects reproduces 1.254e-2 (the old M9 Bitters
     give 1.4225e-2).
   - Measured on 120 Hz pigbrother Archive files
     (`examples/identify_inductances_archive.py`): L_B = 1.7–1.95e-2 H over 8
     files, which excludes 1.254e-2. L_H and M are not resolved by the
     measurement (lag-dependent).
   - All M23072801 configs (`examples/M9_M23072801/circuits*.json` and the
     C0–C9 campaign configs) now use the magnettools values: L_H = 0.0023199,
     L_B = 0.018581, M_HB = 0.002692 H.

4. **Test** in `to_duckdb/tests/test_export_inductance_matrix.py`, run
   against `test-magnetdb.duckdb`. Skip if magnettools can't be imported
   (see `checks.py`). Run the export on one assembly with geometry; check
   the labels' prefixes and order (`H*`, then `B*`, then `S*`), that
   the matrix is symmetric, and that the diagonal is > 0. With
   `--pair-tubes` on an assembly with an even tube count: pair labels
   `H1H2, H3H4, …`, and `L_H1H2 = L_H1 + L_H2 + 2 M_H1,H2` against
   `OUT.csv`; with an odd count, the script exits with the magnettools
   `ValueError` message.
   → verify: `pytest tests/test_export_inductance_matrix.py`.

5. **Hand-off to magnet-scipy.** Copy `OUT.csv` (+ `_pairs`, `_summary`,
   `_labels`) to `examples/M9_M23072801/`, then add `circuits-elements.json`
   (`matrix_group`, `resistance_csv: R_*.csv`,
   `mutual_inductances: "<OUT>_pairs.csv"`). This unblocks step 6 of
   [element_voltages.md](element_voltages.md).

## Decisions

Settled (2026-10-21):

1. The code goes in a standalone `export_inductance_matrix.py`,
   using only the public helpers. It is not added as a subcommand of
   `stress_map.py`.
2. Output is a CSV only for now. No DB table yet; revisit when several
   assemblies need it.

Settled (2026-11-23):

3. Helix pairs come from magnettools' `pair_tube_inductances`
   (`--pair-tubes`), not from a regrouping in this script or in
   magnet-scipy.

## Out of scope

- Generating the `R_*.csv` element resistance files from the DB. They
  already exist for M9_M23072801.
- Fixing `demos/test-hoopstress.py` (stale `site_name=` keyword).
- Tagging/releasing magnettools with `pair_tube_inductances` (d4b4816).
