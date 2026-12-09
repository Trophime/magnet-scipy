# Friction model per magnet

Status: proposed 2026-12-04, not implemented.
Repos: python_magnetcooling (base `msite_to_assembly`), python_magnetworkflows
(vendored python_magnetcooling submodule to bump), magnet-scipy
(`examples/numerical_commissioning.py`).

## Why

Insert channels (between helices) are nearly smooth. Bitter cooling holes and
the bore clearances are rough, and the plate-to-plate junctions add losses
along the stack. One friction setting for the whole site cannot represent both.

## What the code does today

- `--friction` is one CLI argument for the run. `feelpp.py:174` passes it to
  every target: `friction_model=args.friction`.
- `thermohydraulics.py:234` builds the model with
  `get_friction_model(inputs.friction_model)`. Roughness is not passed, so it
  is always ε = 0.012 mm. `constant_value` is not passed either, so `Constant`
  is always 0.055.
- Only Colebrook, Swamee and Rough use ε (through ε/Dh). Blasius, Filonenko
  and Karman are smooth-pipe laws. Constant ignores both Re and ε.
- `Pextra` and the fuzzy factor are already per magnet: `measures.py`
  (`configure_magnet_target`) reads them from the magnet's `--mdata` values
  (`pextra`, `heatCorrelationFuzzyFactor`) into `targets[target]`, and
  `feelpp.py` reads them back. Friction will use the same route.

## Design

Three optional keys in each magnet's `--mdata` entry, next to `pextra`:

| key | meaning | default when absent |
|---|---|---|
| `friction` | model name (Constant, Blasius, Filonenko, Colebrook, Swamee, Karman, Rough) | `args.friction` |
| `roughness` | absolute roughness ε [m] | 0.012e-3 (current value) |
| `frictionConstant` | f for `Constant` | 0.055 (current value) |

When none of the keys is set, the results stay identical to the current code.
That matters for downstream users such as the M2 2026 student project.

Scope: one setting per magnet. A different ε per channel type (Bitter holes vs
bore clearances) is a possible follow-up. Its only input would be the channel
name (`Slit0`, `Slit<N+1>`), and it would also need the clearance question in
[bitter_cooling_clearances.md](bitter_cooling_clearances.md) settled first.

## Steps

1. **python_magnetcooling: `thermohydraulics.py`**
   - `ThermalHydraulicInput`: add `roughness: float = 0.012e-3` and
     `friction_constant: float = 0.055`.
   - Line 234: `get_friction_model(inputs.friction_model,
     roughness=inputs.roughness, constant_value=inputs.friction_constant)`.
   - `compute_single_channel`: same two keyword arguments, passed through.
   - Update the NumPy docstrings, with ε in [m].
   → verify: new unit tests (a) `Constant` with `friction_constant=0.04` returns
   0.04; (b) Colebrook with ε = 1e-6 and ε = 5e-5 gives a lower U for the
   larger ε at the same ΔP; (c) defaults give the same `ChannelOutput` as
   before (regression on an existing test case).
2. **python_magnetcooling: `feelpp.py:174`**
   `friction_model=targets[target].get("friction", args.friction)`,
   `roughness=targets[target].get("roughness", 0.012e-3)`,
   `friction_constant=targets[target].get("frictionConstant", 0.055)`.
   Print the model, ε and f per target once per run, so the log shows what was
   used.
   → verify: adapter test with two targets using different models.
3. **python_magnetworkflows: `measures.py` (`configure_magnet_target`)**
   Copy `friction`, `roughness` and `frictionConstant` from `values` into
   `target_config` when present, as is done for `pextra`. Bump the vendored
   python_magnetcooling submodule.
   → verify: `loadMdata` test, where an mdata with the keys gives targets
   carrying them.
4. **magnet-scipy: `examples/numerical_commissioning.py`**
   Add `--friction-magnet NAME=MODEL`, `--roughness NAME=EPS` and
   `--friction-constant NAME=F`, appendable like `--fuzzy`, and write them into
   the `build_mdata` entry. Keep the global `--friction` as the default.
   → verify: the `select`/`setup` stage prints an mdata containing the keys.
5. **End-to-end check** on M23072801 (insert + Bitters):
   - baseline: `--friction Constant` (current behaviour);
   - insert `Colebrook`, ε = 1e-6 m; Bitters `Constant` 0.055;
   - compare U and f per channel (`cf_<channel>` columns) and Tout per magnet.
   → verify: the baseline is unchanged against the previous run; in the second
   run, the insert f drops to ~0.015–0.02 and its U rises; the Bitter results
   are unchanged.

## Open questions

- Should ε and f eventually be stored in MagnetDB, as a magnet property, rather
  than passed per run? The fit in
  [friction_roughness_pextra_fit.md](friction_roughness_pextra_fit.md) would
  supply the values.
- In `gradH*` modes, `Pextra` is applied per channel as K·ρU_i²/2. Piping
  between the pressure taps and the magnet is in series and scales with the
  total Q. This is not part of this change, but it matters for the fit (see
  the other plan).
