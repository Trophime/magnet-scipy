# Cooling update: refactor vs jermuzet fork (review, 2026-12-04)

Reference results (R in examples/ and benchmarks/) were computed with
`jermuzet/python_magnetworkflows` (local clone `~/github/jeremie-mworkflows`,
branch `refactor` 40543e5, `error.py` + `cooling.py` + `waterflow.py`).
The refactor moved this code into python_magnetcooling (`msite_to_assembly`),
called from python_magnetworkflows `separate-cooling` `error.py` through
`FeelppThermalHydraulicAdapter`.

The pre-refactor python_magnetworkflows (`1598194^`) has the same physics as the
fork, plus `pextra` (default 1), the gradHZ FluxZ → Flux aggregation and the
`--update_cooling` switch. The diff ignoring whitespace shows only logging and asserts besides these.

## 1. Flow source: FIXED

| Level | Fork | msite_to_assembly before (b3bd7e8) | msite_to_assembly now (bbb6e07) |
|---|---|---|---|
| `mean` | pump law Q(I) | pump law | pump law |
| `grad` | pump law Q(I) | ΔP | **pump law** |
| `meanH` | ΔP per channel, start U = Q(I)/ΣSh | pump law split ∝ Sh | **ΔP per channel, start Q(I)/ΣSh** |
| `gradH` | ΔP per channel, start Q(I)/ΣSh | ΔP, start 5 m/s | ΔP, **start Q(I)/ΣSh** |
| `gradHZ(H)` | ΔP per channel, start Q(I)/ΣSh | ΔP, start 5 m/s | ΔP, **start Q(I)/ΣSh** |

python_magnetcooling `fix/flow-source-fork` 5718cd0, merged `--no-ff` into
`msite_to_assembly` as bbb6e07. It is local only, not pushed, and no submodule pin has been bumped.
- `CoolingLevel.uses_pump_flow` (= not per-channel) drives the dispatch, the validation,
  the flow split, `compute_from_waterflow` and the adapter. `is_mean` keeps its
  name-based value, now documented as "uniform Robin temperature".
- `ThermalHydraulicInput` / `compute_single_channel` default to `GRAD_H`. Under the old
  `GRAD` default, a call without a pump flow would now raise.
- Tests: `tests/test_flow_source.py` (12 tests, 8 failed before the fix); 170 pass.

The ΔP-driven variant for every level is unchanged on `fix/dp-driven-all-levels` (446adac)
and `fix/h-mode-damping` (472e6c1, 6d40d60, built on 446adac). Both now conflict with
`msite_to_assembly` in `thermohydraulics.py` / `channel.py`.

Runs to redo against the reference: `grad` (was ΔP 127 l/s, now pump law 115 l/s
for M9 Bitters 33 kA) and `meanH` (was 115 l/s split ∝ Sh, now ΔP ≈ 120 l/s like `gradH`).

## 2. Other deviations from the fork (NOT changed, decisions needed)

| # | Item | Fork | msite_to_assembly | Impact |
|---|---|---|---|---|
| a | Outer convergence `err_max_dT` (vs `--heatTol`, solver.py:353) | \|1 − dTw_old/dTw_new\| | \|1 − Tout_old/Tout_new\| with T in K | criterion ≈ Tout/dTw ≈ 7–15× looser → runs stop earlier |
| b | Global levels with several Tw/hw/dTw sets | every set i updated (Dh[i], L[i], Tw[i]) | only set [0], with Dh[0], L[0], ΣSh | none with python_magnetsetup 79ca510 (one set per magnet); wrong with older setups (per-Bitter sets) |
| c | Global ΔT water properties | ρ·cp at inlet Tw | refined at Tw + dT/2 | fork dTw 0.8 % lower (≈ 0.3 K on 41 K) |
| d | Per-channel inner loop | until \|1 − Q_new/Q\| ≤ 1e-3, unbounded | max 10 its, flow AND dT criteria, inner relax with `relax` | same fixed point if converged; with relax > 0 relax applies twice |
| e | Outer relax | H levels only (dTw, h, Tw(z), h(z)) | every level (error.py:453) | none at relax = 0 (default) |
| f | gradHZ h | one h at Tin + dTw/2 | mean of the section h | small |
| g | gradHZ start | previous Tw table | Tin + 10 K per section | starting point only (10-it cap) |
| h | gradHZH hw table | n+1 node values | n section values | **crash**: `_tw_data["hw"] = n values` on an (n+1)-row table → ValueError (checked with pandas). FIXED, see §3 |
| i | Montgomery | (T − 273) | (T − 273.15) | fork h +0.15 % |
| j | Dittus / Colburn / Silverberg | broken (tuple from `Uw`, h = Nu/Dh without k) | correct, but `fuzzy` ignored | reference results can only be Montgomery |
| k | Swamee | 1.3254, 3.75 | 1.325, 3.7 | negligible |
| l | Pump law Q, P, ΔP | — | identical formulas | none |
| m | Pextra | 1 (pre-refactor: `pextra`) | `pextra`, default 1 | none at default |

Recommendation: restore (a) to the fork definition, because it changes when runs stop and
`fix/h-mode-damping` already uses a dTw-based error. Fix (h) whenever gradHZH is used.
Restore (b) only if older setups must still run. Leave (c), (i) and (k) as they are, since each is under 1 %.

## 3. gradHZH: DEFINED (2026-12-04)

The jermuzet python_magnetsetup has no gradHZH (all branches, PRs, history), and gradHZ
exists only on `v110_supra` / `v110_newtemplates`. The fork's gradHZH lived in
python_magnetworkflows: `run.py` ran a `gradHZH/` setup with `--cooling gradHZ`, and
`error.py` used one h per Z when `hw_<channel>` was a table, reading and writing the `hw`
column of `Tw_<channel>.csv` at the n+1 nodes. No such setup was found on disk, so
the setup format below is inferred from that code.

On MagnetDB `msite_to_assembly`, gradHZH was listed in the commissioning "all" loop but
had no template, so the setup raised a KeyError. The solver would then also have failed (§2 h, plus `relax * dict`).

| Repo | Commit (merged `--no-ff`, local, not pushed) | Change |
|---|---|---|
| python_magnetsetup | 9bb97a5 → msite_to_assembly 26be53b | gradHZH → gradHZ templates (18 entries); `hw_<channel>` = fit on the `hw` column of `Tw_<channel>.csv`; tables get `hw` = 58222.1 |
| python_magnetcooling | 8ccb732 → msite_to_assembly ddd48a9 | gradHZH h at the n+1 boundaries (local T, P); a table `hw_<channel>` gets no scalar update |
| python_magnetworkflows | 94f127b → separate-cooling be556d5 | `run.py` no longer rewrites gradHZH as gradHZ |

Tests: setup 493, cooling 173, workflows (pure Python) 46 pass. Checked without Feel++: setup →
adapter → error.py relax on a 2-channel insert, `hw` tables kept, Tw/hw columns updated.
Not done: no Feel++ run yet; python_magnetapi `setup --cooling` choices still lack gradHZH.
Under `--no-reloadcfg`, Z levels never re-read the tables (existing limitation, same in the fork).
