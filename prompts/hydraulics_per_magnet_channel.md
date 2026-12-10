# Friction and Pextra per magnet and per cooling channel

Status: plan 2026-12-10, not implemented. Merges the implementation parts of
[friction_per_magnet.md](friction_per_magnet.md) and
[pextra_per_channel.md](pextra_per_channel.md); the clearance geometry stays in
[bitter_cooling_clearances.md](bitter_cooling_clearances.md).

## Why

- The flowmeters read low: k = Q_meter/Q_true ≈ 0.88 (Bitters) and 0.90
  (insert) on M23072801. Per meter, from the magnet-side energy balance; see
  pextra_per_channel.md.
- Even against the corrected flow (~128–131 l/s), the computed Bitters flow
  (153–160 l/s, Blasius, `grad`) is ~20 % high, while the insert is close.
  The Bitters friction and/or Pextra are not what the defaults assume, and
  one site-wide `--friction` with K = 1 cannot fit both magnets.
- Within a magnet, the channel types differ: insert channels between helices
  vs bores, Bitter holes vs the inner/outer clearances (grooved cylinders,
  geometry still unknown). Per-channel K and ε give a way to represent them
  until the clearance geometry is settled.

## Design

In each magnet's `--mdata` entry (python_magnetworkflows
`configure_magnet_target`, next to the existing `pextra` and
`heatCorrelationFuzzyFactor`):

```json
"pextra": 1.5,
"friction": "Colebrook",
"roughness": 2e-5,
"frictionConstant": 0.055,
"channels": {
    "*_Slit0":  {"pextra": 0.5, "roughness": 5e-5},
    "*_Slit13": {"friction": "Constant", "frictionConstant": 0.08}
}
```

- Magnet keys: `pextra` (exists), `friction` (model name, default
  `--friction`), `roughness` ε [m] (default 0.012e-3), `frictionConstant`
  (default 0.055).
- `channels`: overrides by channel name, matched with `fnmatch` on the full
  name used in `Dh_<cname>`, so `*_Slit0` hits `M9_Bi_Slit0` and `M9_Be_Slit0`
  and a full name hits one channel. Several patterns may match a channel; the
  most specific one (no wildcard first, then the longest pattern) wins. Each
  override may set any of the four keys; unset keys fall back to the magnet.
- No key set gives exactly today's results (needed for the M2 2026 student
  project).
- Global levels (`mean`, `grad`, `gradZ`) have one equivalent channel per
  magnet: only the magnet keys apply; `channels` is ignored with a warning.

## Steps

1. **python_magnetcooling `channel.py`**: four optional fields on
   `ChannelInput`: `extra_pressure_loss`, `friction_model`, `roughness`,
   `friction_constant` (None = use the `ThermalHydraulicInput` value).
   `ThermalHydraulicInput` gains `roughness` and `friction_constant`.
   **`thermohydraulics.py`**: `_solve_velocity` takes the friction model and K
   as arguments; `compute` builds one `FrictionModel` per distinct
   (model, ε, f) and the three call sites pass the channel's own.
   NumPy docstrings, ε in [m].
   → verify: (a) defaults give the same `ChannelOutput` as before on the
   existing tests; (b) `Constant` 0.04 returns f = 0.04; (c) two identical
   channels with K = 1 and 3 at the same ΔP have the U ratio
   √((1 + fL/Dh)/(3 + fL/Dh)); (d) Colebrook ε = 5e-5 gives lower U than
   1e-6; (e) same as (c) in `gradHZ`.
2. **python_magnetcooling `feelpp.py`**: read the magnet keys from
   `targets[target]`, resolve `channels` per channel name in the per-channel
   branch, and print once per run a table channel → (model, ε, f or K).
   → verify: adapter test with a 3-channel target and two patterns.
3. **python_magnetworkflows**: `magnet_type.py` validates the new keys
   (positive numbers, known model names, `channels` a dict of dicts);
   `measures.py` copies them into `target_config`. Bump the vendored
   python_magnetcooling.
   → verify: `loadMdata` test with all keys.
4. **magnet-scipy `examples/numerical_commissioning.py`**: per magnet
   `--pextra NAME=K`, `--friction-magnet NAME=MODEL`, `--roughness NAME=EPS`,
   `--friction-constant NAME=F`, and `--channel-hydraulics FILE.json` for the
   `channels` overrides; written into `build_mdata`.
   → verify: the setup stage prints the mdata with the keys.
5. **Runs on M23072801** (calcul22, `meanH`/`gradH`, Tw 14 °C plateau), flow
   compared with Q_meter/k (k_B 0.876, k_H 0.903):
   - baseline (current defaults);
   - Bitters: Blasius + K from 1 to 5; Colebrook with ε scanned;
     `Constant` f scanned: which gives ~129 l/s, and what each does to R and
     the Bitter taps;
   - clearances: K and ε on `*_Slit0` / `*_Slit<N+1>` set so that they carry
     little flow (proxy for sealed or grooved), vs the default;
   - insert: Colebrook ε = 1e-6 vs `Constant` 0.055, K = 1.5 in the channels
     between helices.
   → verify: the baseline matches the previous run; report flow, Tout,
   R per magnet and per tap (`benchmarks/tap_residuals.py`).

Steps 1–2 are in python_magnetcooling only and can be tested without Feel++.

## Not in this plan

- A series loss R·Q_total² (headers, strainer): add only if step 5 shows that
  channel-local K/ε cannot fit the Bitters total flow and the taps together.
- Fitting ε/K: see [friction_roughness_pextra_fit.md](friction_roughness_pextra_fit.md)
  (per-magnet at best; per-channel values come from geometry or from step 5
  sensitivity, not from a fit).
- Clearance geometry (grooves, sealed or not, "not cooled" channels):
  python_magnetgeo/python_magnetsetup work in bitter_cooling_clearances.md.
  The overrides here only change their hydraulics, not their heat-transfer
  area or their Robin condition.

## Open

- Base branch in python_magnetcooling: `fix/h-mode-damping` (all current H
  runs use it, unmerged and unpushed) or `msite_to_assembly`. On
  `msite_to_assembly`, `mean`/`meanH` still split the flow by Sh
  (`_distribute_flow`), so per-channel K/ε would act only in `grad*`; from
  `fix/dp-driven-all-levels` (446adac) on, U comes from ΔP at every level.
  Hence stack on `fix/h-mode-damping`.
