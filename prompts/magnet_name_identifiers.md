# Magnet and part names that are not valid identifiers

Drafted 2026-12-01, after the FE inductance run of M9_A230801_00 failed
(see [inductance_matrix_fem_script.md](inductance_matrix_fem_script.md),
"Known issues"). Fix to be made upstream (python_magnetgeo,
python_magnetsetup, python_magnetgmsh, python_magnetworkflows); magnet-scipy
only follows.

## Problem

In an assembly, every marker, material, parameter and expression symbol of a
magnet is prefixed with the magnet name (`<mname>_`). Bitter coil names are
used the same way. A name with a character that is not allowed in an
identifier, e.g. the Bitters magnet `M9Bitters-newBi08`, gives symbols such
as `M9Bitters-newBi08_Tinit`, which Feel++ (GiNaC) reads as
`M9Bitters - newBi08_Tinit`: the compilation of the expression fails
(`'M9Bitters' was not declared in this scope`) and the run stops.

M9_A230801_00 setup (`numerical_commissioning.py --stages setup`):

- 27 of 611 parameters contain `-`: `<mname>_Tinit`, the cooling parameters
  `hw_`, `Tw_`, `dTw_`, `Dh_`, `Sh_`, `Zmin_`, `Zmax_` of each Bitter coil,
  `N_<marker>` and `U_<marker>`;
- 47 expressions use them: the heat Robin conditions of every Bitter slit,
  the initial temperature, the `Intensity_%1%` / `Power_%1%` statistics
  (`N_%1%` with `%1%` = marker).

Single-magnet setups are not affected (no prefix). Any assembly holding such
a magnet is: commissioning, inductances, anything using the setup.

Workaround used for the inductance run: replace `M9Bitters-newBi08` by
`M9Bitters_newBi08` in every text file of the setup (json, cfg, geometry
YAMLs, `setup.json`, and the name of `M9Bitters-newBi08.yaml`) after the
`setup` stage and before the `mesh` stage, so that the mesh markers carry the
same name.

## Where names become identifiers

| Repo | Place | Builds |
|---|---|---|
| python_magnetgeo | `get_names(mname)` of `Insert`, `Helix`, `Bitters`, `Bitter`, `Supras`, `Supra`, `SupraStructure`, `Screen`, `Assembly` (e.g. `Bitters.py:232,312`, `Bitter.py:294,420`, `Assembly.py:188,261`) | marker (physical) names `<mname>_…` |
| python_magnetgmsh | `axi/Bitter.py:258-264` (`prefix`, boundary names `HP`, `BP`, `Slit<i>`), `cfg.py:169-171,253`, and the `get_names()` calls (`axi/Insert.py:268`, `axi/Bitter.py:249`, `axi/MeshAxiData.py:214,290`) | mesh markers |
| python_magnetsetup | `prefix = f"{mname}_"` in `jsonmodel.py:50,134,178,348,596`, `bitter.py:45-47`, `insert.py:153-155`, `supra.py` | parameters, materials, models, boundary conditions |
| python_magnetsetup | templates using `%1%` in a symbol name: `N_%1%` (26), `Intensity_%1%` (14), `Power_%1%` (13) | statistics whose symbol is `<param>_<marker>` |
| python_magnetworkflows | `filter` of `--mdata` (`commissioning.py:111,216,250`, `measures.py:482`, `export.py:32`), regexes like `Tw_{mfilter}\w+` (`measures.py:186-214`) | parameter lookup by name |
| magnet-scipy | `build_mdata` (`"filter": f"{name}_"`), `fem_inductance_matrix.list_elements` (`Conductor_<prefix>…`) | mdata, element materials |

python_magnetgeo's `validate_name` only checks that a name is a non-empty,
non-blank string.

## Options

1. **Sanitize at the source (recommended).** One helper in python_magnetgeo,
   e.g. `identifier(name)`: replace every character outside `[A-Za-z0-9_]`
   by `_` (and prefix `_` if the name starts with a digit). Use it wherever a
   magnet or part name becomes part of a marker, material, parameter or
   symbol: the `get_names()` prefixes, python_magnetgmsh's boundary names,
   python_magnetsetup's `prefix` and Bitter coil names, the workflow
   `filter`, magnet-scipy's `build_mdata` and `list_elements`. The real name
   stays everywhere else (DuckDB keys, YAML `name`, `setup.json` currents,
   mdata keys, file names).
2. **Reject such names.** Make `validate_name` (or the magnetdb import)
   refuse non-identifier names. Simple in code, but `M9Bitters-newBi08` (and
   any similar name) must then be renamed in DuckDB and in everything that
   refers to it (records, assemblies, YAML files).
3. **Sanitize only in python_magnetsetup and python_magnetgmsh.** Avoids
   touching python_magnetgeo, but duplicates the rule in two repos that must
   stay in step (markers from one, symbols from the other).

## Plan (option 1)

1. **python_magnetgeo**
   - Add `identifier(name: str) -> str` (NumPy docstring) and use it for the
     `<mname>_` prefix of every `get_names()` and for part names that enter
     marker names.
   - Tests: `identifier("M9Bitters-newBi08") == "M9Bitters_newBi08"`,
     unchanged for valid names; `Bitters.get_names("M9Bitters-newBi08")`
     has no `-`.
   - → verify: existing tests unchanged (valid names give the same markers).
2. **python_magnetgmsh**
   - Use `identifier()` for `prefix` in `axi/Bitter.py`, `cfg.py` and any
     other name-built marker.
   - → verify: mesh of M9_A230801_00 has no `-` in its physical names; mesh
     of M23072801 alone identical to before (same physical names).
3. **python_magnetsetup**
   - `prefix = f"{identifier(mname)}_"` everywhere; Bitter coil names through
     `identifier()` where they enter materials, parameters and boundary
     names.
   - Safety net: after writing the json, check that every parameter name and
     every symbol listed after `:` in an expression is a valid identifier,
     and fail with the offending names (instead of a C++ compile error at run
     time).
   - Detect collisions (two names giving the same identifier) and fail.
   - → verify: setup of M9_A230801_00 has 0 parameters / symbols with `-`
     (check script in this repo's history: `hyphen_check.py`); setup of
     M23072801 alone byte-identical to before.
4. **python_magnetworkflows**: `filter` built from `identifier(mname)`;
   regexes unchanged (they then only see `\w` names).
5. **magnet-scipy**: `build_mdata` filter and `fem_inductance_matrix`
   prefixes through `identifier()` (from python_magnetgeo, or a local copy
   if the host venv lacks it).
6. **End-to-end check**: FE inductance matrix of M9_A230801_00 from an
   unmodified setup equals the one obtained with the workaround (same
   numbers to solver precision).

## Decisions needed

1. Option 1, 2 or 3.
2. Replacement character (`_`) and the rule for a leading digit.
3. Whether python_magnetgeo should also warn when it sanitizes a name.
