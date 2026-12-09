# Plan: ε-NTU water temperature for the channel cooling models

Follow-up of `prompts/h_mode_cooling_damping.md` (2026-12-03).

## Why

The FE Robin condition uses a water temperature that rises linearly along the
channel (`mean`: Tw + dTw/2; `grad`: linear in z). For a channel with a large
NTU = h·A/(ρ·cp·Q) this is wrong: real water approaches the wall temperature
exponentially and never exceeds it. With the damped update (python_magnetcooling
`472e6c1`) the per-channel runs no longer crash at the first update, but the
M23072801 bore channels (0.1 mm gaps, NTU 8–15) converge towards the fixed point
of the linear model: bore outlet 422 K at iteration 5 and rising (H1 mean
temperature 378 K, i.e. water hotter than the conductor), then boiling
(`gradHZ` Tw 14/20 failed at iteration 3, local Tsat ≈ 426 K at the outlet).

## Model

Wall at uniform temperature T_wall, inlet Tin, NTU as above:

- outlet: dTw = (T_wall − Tin)·(1 − e^(−NTU))
- profile along ζ = (z − Zmin)/(Zmax − Zmin):
  Tw(ζ) = Tin + dTw·(1 − e^(−NTU·ζ)) / (1 − e^(−NTU))
- mean water temperature: Tin + g·dTw, with g(NTU) = 1/(1 − e^(−NTU)) − 1/NTU
  (g → 1/2 for NTU → 0, g → 1 for NTU → ∞).

Consistency with the FE: keep the update dTw = Φ/(ρ·cp·Q) (energy balance on the
FE flux Φ) and change only the Robin water temperature to the profile above
(`grad`, `gradH`) or to Tin + g·dTw (`mean`, `meanH`). At the fixed point,
Φ = h·A·(T_wall − Tin − g·dTw) = ρ·cp·Q·dTw gives exactly
dTw = (T_wall − Tin)·(1 − e^(−NTU)): no wall temperature is needed, and the
energy balance FE ↔ water holds. A cap on dTw alone (Robin unchanged) would
break the energy balance, so it is not an option.

## Changes

1. **python_magnetcooling** (`fix/h-mode-damping`):
   - `ChannelOutput.ntu` = h·A/(ρ·cp·Q) of the converged channel.
   - Damped update: replace NTU/2 by g(NTU)·NTU (the slope of the new Robin
     water temperature), so the damping matches the new loop gain.
   - Adapter: write `NTU_<channel>` with `dTw_<channel>` / `hw_<channel>`.
2. **python_magnetsetup** (new branch from `msite_to_assembly`):
   - `NTU_<channel>` parameter, initial value 1e-3 (≈ today's linear model),
     next to `dTw_<channel>` (insert channels, Bitter slits, global channel).
   - Templates `channel-{mean,meanH,grad,gradH}.mustache` **and**
     `stats_Flux-{mean,meanH,grad,gradH}.mustache` (the flux integrals repeat the
     Robin water temperature): new expressions with `{{NTU}}`.
3. **python_magnetworkflows**: none expected (the adapter returns the extra
   parameter in its updates; to check: `p_params` must list `NTU_*`).
4. **Tests first**: g(NTU) limits; fixed point of the calculator against the
   analytic ε-NTU outlet for an imposed wall temperature; templates render
   with `NTU`; an offline outer-loop replay of the bore (wall responding)
   stays below the wall temperature.

## Decisions (2026-12-03) and implementation

Wetted perimeter; all non-axial levels; `cfpdes/Axi/thmag_hcurl` only.
Implemented, uncommitted: python_magnetcooling `fix/h-mode-damping` (with fixes
1 and 3 of the gradHZ review), python_magnetsetup worktree branch
`feat/epsilon-ntu`. The damped update is the Newton step for a wall at fixed
temperature, which needs the g the FE used: `ChannelInput.ntu_guess` (read
from `NTU_<channel>`; None → the FE uses the linear model, g = 1/2):
dTw = (r·dTw_balance + NTU·g_prev·dTw_prev)/(1 + NTU·g), r = h/h_prev.

## Choices considered

- **Heated area A in NTU.** (a) Wetted perimeter 4·Sh/Dh × L: no new data,
  exact for the insert channels between helices and the Bitter holes, 2× too
  large for the bores and Bitter clearances heated on one wall (insert bores:
  ε ≈ 1 either way; Bitter clearances: ε 0.94–0.98 instead of 0.75–0.85).
  (b) Heated area integrated by the FE on each channel marker (new statistic,
  python_magnetworkflows reader): exact, more plumbing.
- **Levels.** H levels only, or the global `mean`/`grad` too (global insert
  channel NTU ≈ 0.6: mean water temperature +~5 % of dTw, about +1 K).
- **Templates.** Only `cfpdes/Axi/thmag_hcurl` (used now), all `cfpdes/Axi/*`,
  or every variant (≈100 files incl. 3D, CG, HDG).
- **gradHZ** keeps its marching profile (table); coarse sections of the bores
  (up to 104 mm, section NTU ≈ 4) can still overshoot. Not in this step.
