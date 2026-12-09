# Continue: per-channel ("H") cooling instability and its fix

Handoff from the session of 2026-12-03. Read this first, then
`prompts/cooling_dp_driven.md` and `prompts/bitter_axi_cooling_review.md` if more
background is needed. Do not commit, push or merge anything unless the user asks;
the user wants to decide on the commits of the branches listed below.

## Context

Numerical commissioning of the M9 housing with Feel++ (python_magnetworkflows
`commissioning`, driven by `examples/numerical_commissioning.py`):

- insert **M23072801** (a magnet, not an assembly: 14 helices, 15 cooling
  channels `Channel0…Channel14`) at 31 kA;
- **M9Bitters-newBi08** (Bitters M9_newBi08 + M9Be) at 33 kA;
- inlet water Tw 4/10/14/20 °C, fuzzy factor 1.0 for every run.

User constraint: the model must run with **no experimental data except the
current and the inlet water temperature per magnet**. `flow_params` (pump law:
pressure and ΔP vs current) is kept as a station input. Decision: every cooling
level is **ΔP-driven** (velocity from ΔP = (Pextra + f·L/Dh)·ρU²/2; the pump
flow rate is not used). Level names only choose the FE Robin water temperature
(mean: Tw + dTw/2; grad: linear in z; gradHZ: axial table) and global vs
per-channel resolution.

## Branch state (nothing below is committed unless stated)

| Repo (calcul24 `~/github/…`) | Branch | State |
|---|---|---|
| python_magnetcooling | `fix/dp-driven-all-levels` | commit `446adac` (ΔP-driven for every level), not merged into `msite_to_assembly`, not pushed |
| python_magnetcooling | `fix/h-mode-damping` | commit `472e6c1` on `446adac`, not merged, not pushed: H-mode fix, see below |
| python_magnetsetup | `fix/global-channel-without-bores` (from `msite_to_assembly` `79ca510`) | **uncommitted**: `mean`/`grad` global channel leaves the bore channels out of Dh/Sh (`_without_bores` in `jsonmodel.py`, tests `tests/test_bitters_mean_cooling.py`, `tests/test_insert_mean_cooling.py`) |

calcul22 (`ssh -A calcul22`; start detached jobs with
`ssh -n calcul22 '… screen -dm …' < /dev/null > /dev/null 2>&1`):

- `~/github/python_magnetworkflows/python_magnetcooling` is on a local branch
  `fix/dp-driven-all-levels` (`446adac`, via git bundle); the pin is not committed.
- `~/github/magnetdb-duckdb-demo/python_magnetsetup` has the
  `fix/global-channel-without-bores` patch applied (uncommitted). The setup stage
  uses this submodule.
- The H-mode fix is **not** on calcul22 yet.

## Results so far (vs measured, not only vs the FE tables)

`R_14Helices.csv` / `R_M9Bitters_18MW.csv` are older FE tables. The magnet-scipy
benchmarks (`benchmarks/tap_residuals.py`, C0 runs) give measured vs table:
insert H1H2…H11H12 measured +2…+5 %, H13H14 −14 %, Bitters about −3 %.

`grad` + Blasius friction + global channel without bores (calcul22
`~/runs/dp/*_grad_blasius`):

| | vs table | ≈ vs measured | Flow |
|---|---|---|---|
| Insert H1–H12 | −0.3 … −3 % | −4 … −8 % | 143–149 l/s (corrected flowmeter ≈ 151) |
| Insert H13H14 | −14 % | ≈ 0 % | |
| Insert total | −4.5 % | ≈ −4 % | |
| Bitters total | +0.9 … +2.3 % | ≈ +4 … +5.5 % | 153–160 l/s (corrected flowmeter ≈ 129, so ~20 % high) |

So the insert comes out too low, the Bitters too high; no single fuzzy or
friction setting fixes both. Constant f = 0.055 gave insert 93 l/s and +3 % vs table.

## Why the H modes crashed on the insert

Only the H modes have a feedback loop. The global update uses PowerM (total
Joule power, independent of Tw). In the H modes, the power of a channel is the
FE flux Φ_i through its walls, which shifts away from a channel whose water is
hot. The outer loop is an explicit fixed point of gain ≈ −s·NTU/2, with
NTU = 4k·h·L/(ρ·cp·U·Dh) (k = 1 two heated walls, 0.5 for a bore) and s ≤ 1 the
flux response. It diverges when s·NTU > 2.

- Insert main channels: NTU 0.4–0.9. Bores Channel0/14 (MagnetDB bore radii
  19.2/186.1 mm → 0.1 mm gaps, Dh 0.2 mm, L/Dh 1770–2000, U ≈ 6 m/s, Montgomery
  h up to 105 kW/m²K at T_mean 135 °C): **NTU 8–15**.
- meanH/gradH: Channel0 dTw 12.74 → 263 K at the first update, then Φ0 < 0 →
  `ValueError: Power cannot be negative` (then Feel++ segfault 139).
- gradHZ: dies at iteration 0 inside the axial marching: the imposed section
  flux boils the bore water (P ≈ 22.9 bar) → IAPWS "Incoming out of bound".
- Bitters: hole rings NTU 1.1–1.25, clearances Slit0/Slit(N+1) 2.8–3.75; they
  converge (ratio 0.3–0.6 per iteration), so s < ~0.5 there.
- Montgomery is out of range in the bores (Re ≈ 1200 at the inlet temperature,
  laminar Nu ≈ 5.4 → h ≈ 16 kW/m²K).

Implementation findings: `relax` (weight of the **old** value; the user's
a = 1 − relax) defaults to 0 and `numerical_commissioning.py` cannot set it, so
no run was relaxed. python_magnetworkflows `error.py:453` relaxes the parameter
updates between outer iterations (correct place, as in the 2023 code), but the
calculator also relaxed inside its per-channel inner loop (useless there). The
gradHZ Tw(z) table was written by the adapter directly, so never relaxed. The
convergence error had become |1 − Tout_old/Tout_new| in K (about 15× looser
than the pre-refactor |1 − dTw_old/dTw_new|). The pre-refactor gradHZ code had
an aliasing bug (`Tw_z = Tw_z_old`) that made its profile relaxation a no-op.

## The fix on `fix/h-mode-damping` (commit `472e6c1`)

Files: `python_magnetcooling/{thermohydraulics,channel,feelpp}.py`, new
`tests/test_channel_damping.py`.

- Per-channel levels with a previous dTw: damped update
  `dTw = (dTw_balance + NTU/2·dTw_prev)/(1 + NTU/2)`, NTU on the wetted
  perimeter (`_half_ntu`), an upper bound of the heated one, so no oscillation.
  Fixed point unchanged. Global levels are not damped.
- gradHZ/gradHZH: the adapter passes the previous Tw table as
  `AxialDiscretization.temp_guess`; the profile is damped the same way and water
  properties are evaluated on the damped profile only.
- `ThermalHydraulicInput.relaxation_factor` removed (outer `relax` stays in
  python_magnetworkflows `error.py`).
- Error = |1 − dTw_prev/dTw_balance| on the undamped balance
  (`ChannelOutput.temp_rise_balance`), for every level.
- Tests: 174 passed, 1 skipped; ruff clean. Run them with
  `~/github/magnetdb-duckdb-demo/.venv/bin/python -m pytest -q -o addopts="" -p no:cacheprovider`
  from the repo root (the repo `venv` has no pytest; do not create a `.venv`).
- Offline replay: bore first update 263 → 45.7 K; gradHZ bore no longer boils
  (46 K); main channel keeps 82 % of its step. Toy outer loop with a fixed wall
  (`~/runs/dp/outer_loop.py` on calcul22, run with `PYTHONPATH=<python_magnetcooling>`):
  converges to 60.5 K in about 10 iterations; undamped gives Φ −416 kW at it 1.

Known limits:

- The converged bore solution is stable but not physical: outlet water hotter
  than the wall (338 K vs 316 K in the toy loop) because the mean/linear water
  temperature model is wrong for NTU > 2. Needs ε-NTU:
  dTw = (T_wall − T_in)·(1 − e^(−NTU)).
- Bores are heated on one wall, so the wetted-perimeter NTU is about 2× the
  real one; if the FE flux response s is small, outer convergence could be slow
  (≈ 0.85 per iteration, close to `itermax` 40).

## Next steps (wait for the user's go on each)

1. Commit `fix/h-mode-damping` (and decide on `fix/dp-driven-all-levels`,
   `fix/global-channel-without-bores`, the python_magnetworkflows cooling pin).
2. Deploy to calcul22 (git bundle into
   `~/github/python_magnetworkflows/python_magnetcooling`), rerun in `screen`:
   insert 31 kA Tw 4 °C `meanH`, `gradH`, `gradHZ`; Bitters 33 kA `meanH` as a
   regression check (it converged in 5 outer iterations before). Watch the outer
   iteration count and the bore dTw history (`~/runs/dp/iter_params.py`, `ntu.py`).
3. ε-NTU for physically bounded channels.
4. Open modelling items: real insert bore radii (are the 0.1 mm gaps real?);
   Bitters flow ~20 % high with Blasius (missing manifold losses, `Pextra`,
   per-channel L); insert inner pairs 4–8 % low; rerun
   `benchmarks/tap_residuals.py` with the new FE tables to compare per tap
   directly with the measurements.

## Run recipes

- Launchers on calcul22 `~/runs/dp/`: `run_all.sh` (Bitters, 5 models × 4 Tw),
  `run_m23.sh` (insert), `run_blasius.sh setup|run` (grad + Blasius, both
  magnets). They capture `rc=$?` before any `$(date)`.
- Result extraction: `compare_blasius.py` (vs reference tables),
  `iter_params.py <setup dir> [channels]` (Dh, Sh, L, Tw, dTw, hw per
  iteration json), `ntu.py insert|bitters …` (per-channel NTU and gain),
  `bore_channel.py`, `bore_relax.py` (offline bore replay).
- Feel++ venv: `~/.venvs/feelpp-v0.112.0-trixie` (has iapws); setup/driver venv:
  `~/github/magnetdb-duckdb-demo/.venv`. Feel++ log timestamps are UTC.
