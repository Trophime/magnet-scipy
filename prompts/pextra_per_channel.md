# Pextra per channel in the H cooling levels

Status: investigation 2026-12-10, not implemented.
Related: [friction_per_magnet.md](friction_per_magnet.md),
[friction_roughness_pextra_fit.md](friction_roughness_pextra_fit.md),
[h_mode_cooling_damping.md](h_mode_cooling_damping.md) (Bitters flow ~20 % high).

## What the code does today

python_magnetcooling (`fix/h-mode-damping`), every level solves U from

    ΔP = (Pextra + f·L/Dh) · ρU²/2          (thermohydraulics.py `_solve_velocity`)

- `Pextra` is one scalar, `ThermalHydraulicInput.extra_pressure_loss`, applied to
  every channel (`_compute_channel_uniform`, and twice in `_compute_channel_axial`).
- The Feel++ adapter reads it per target: `targets[target].get("pextra", 1)`
  (feelpp.py:176).
- python_magnetworkflows sets `target_config["pextra"]` from the mdata key
  `pextra` (measures.py:397). `magnet_type.py:74` requires a number > 0.
- magnet-scipy `examples/numerical_commissioning.py` never writes `pextra`
  into the mdata, so every run so far used K = 1.
- Pextra never enters the Feel++ model. It only sets U, and so h and dTw, on
  the Python side. A per-channel value therefore needs no template or
  python_magnetsetup change.
- No test covers Pextra (`grep pextra tests/` is empty).

## How much K matters per channel

Share of the loss taken by K = 1, K/(K + f·L/Dh), and the change in U when K
goes from 1 to 2 at fixed ΔP. Geometry from
`hifimagnet.cases/cfpdes/M9Bittersold_M19061901-Axi_thmagel` (old setup; L is
the cooled length Zmax − Zmin, not the full hydraulic path):

| Channels | Dh [mm] | L [m] | f = 0.055: K share / ΔU | f ≈ 0.025 (smooth/Blasius): K share / ΔU |
|---|---|---|---|---|
| M19061901 Channel1–13 (between helices) | 1.8 | 0.27–0.41 | 7–11 % / −4 to −5 % | 15–20 % / −7 to −8 % |
| M19061901 Channel0 (inner bore) | 1.52 | 0.35 | 7 % / −3 % | 15 % / −7 % |
| M19061901 Channel14 (outer bore) | 0.5 | 0.40 | 2 % / −1 % | 5 % / −2 % |
| M9 Bitters holes (Slit1–N) | 2.0 | 0.61 | 6 % / −3 % | 12 % / −6 % |
| M9 Bitters clearances (Slit0, SlitN+1) | 0.5–0.59 | 0.61 | 2 % / −1 % | 4 % / −2 % |

So:

- With `Constant` f = 0.055, K is a small correction everywhere. Even a
  per-channel K that differs by a factor 2 moves the split by only 3–5 %.
- With a smaller f (Colebrook on a smooth insert, Blasius on the Bitters), K
  carries 15–20 % of the loss in the main channels. Then per-channel K matters
  as much as the K/ε question in the fit plan.
- The "Bitters flow ~20 % high" in h_mode_cooling_damping.md (computed
  153–160 l/s vs 129 l/s) is relative to the flowmeter corrected by
  k_cal ≈ 0.89. That k_cal comes from the combined M9 balance (insert +
  Bitters meters summed, one mixed Tout), so it cannot calibrate the Bitters
  meter alone. Checked per meter on 2026-12-10 (pupitre steady plateaus,
  k = ρcp·Q_meter·(Tout − Tin) / (Pmagnet + P_hyd), i.e. Q_meter/Q_true):
  - M10 Bitters-only assemblies (insert loop off, Tout = Bitters outlet):
    k_B = 0.88–0.94 per assembly from 2020 on, 0.77–0.85 in 2018. A fit
    ΔT = k·X + δ gives a Tin offset |δ| < 1 K and the same k.
  - M9 (no Bitters-only assembly in MagnetDB): 29 plateaus with the insert loop
    off give k_B = 0.83–0.90; M9_A230801_00 (M23072801) 0.90. The two-meter
    regression on insert + Bitters plateaus (2020–2026, poorly conditioned,
    corr ≈ −0.97) gives k_B 0.82–0.92 and k_H 0.87–0.94; M9_A230801_00:
    k_B 0.876, k_H 0.903.
  So the Bitters meter reads ~10–14 % low, which only moves the reference from
  ~115 l/s (raw) to ~128–131 l/s. Matching 153–160 l/s would need
  k_B ≈ 0.73. Heat lost to the air would make the true flow even lower. **The
  ~20 % excess stays after the per-meter correction**: it is a model
  excess, not a flowmeter bias.
- With Blasius (f ≈ 0.027 at Re ≈ 2e4, f·L/Dh ≈ 8) the loss factor would
  have to grow ×1.44, i.e. K ≈ 5 on the holes, far above entrance + exit
  (≈ 1.5). Candidates: a repeated loss at the plate junctions, series losses
  (headers, strainer), a longer hydraulic path than the cooled length, or the
  global-channel Dh/Sh (bores included).

## Physics: what a per-channel K should hold

Entrance and exit of channel i, from or into a plenum of area A_p (Idelchik,
sharp edges):

    K_in,i  ≈ 0.5·(1 − Sh_i/A_p)^0.75      (sudden contraction)
    K_out,i ≈ (1 − Sh_i/A_p)²              (sudden expansion)

For Sh_i ≪ A_p this gives K_i ≈ 1.5 for every channel. Real differences
between channels come from:

- **Inlet/outlet geometry, not area ratio**: insert channels fed through holes
  in the end rings/collars, bores fed directly from the bore annulus, Bitter
  holes entering through the end plate vs clearances open to the header.
- **Rounded or chamfered entries**: K_in drops to 0.05–0.2.
- **Repeated singular losses** (Bitter plate/insulator junctions every pitch
  p): K_j·L/p, which is per channel type (hole vs clearance) and acts like
  extra friction.

Two things that a per-channel K must **not** absorb:

- **Series losses** (headers, piping, strainer between the HP/BP taps and the
  magnet): R·Q_total², which is the same for all channels at a given total
  flow. As a per-channel K it would scale with U_i² instead of Q², and would
  bias the split. It needs a separate term:
  ΔP_channels = ΔP_measured − R·Q_total², solved together with Q_total = Σ Sh_i U_i.
- **Fitted values**: per-channel K cannot be identified from the data. The fit
  plan already finds that per-magnet K vs ε is not identifiable for the
  Bitters with the current data. Per-channel K must come from geometry
  (handbook values), not from a fit.

## Proposed change (minimal)

1. **python_magnetcooling `channel.py`**: `ChannelInput.extra_pressure_loss:
   Optional[float] = None`. `thermohydraulics.py`: the three `_solve_velocity`
   calls use `channel.extra_pressure_loss` when set, else
   `inputs.extra_pressure_loss`. Global levels are unchanged (one channel).
   → verify: new tests: (a) None gives the same `ChannelOutput` as today;
   (b) two identical channels, K = 1 and K = 3, at the same ΔP: U ratio equals
   √((1 + fL/Dh)/(3 + fL/Dh)) with `Constant` f; (c) same in `gradHZ`.
2. **python_magnetcooling `feelpp.py`**, per-channel branch: if
   `targets[target]["pextra"]` is a dict, set each channel's K from it by
   channel name (as in `Dh_<cname>`), falling back to its `"default"` key,
   then to 1. A scalar keeps today's behaviour. Log K per channel once per
   run.
   → verify: adapter test with a dict on a 3-channel target.
3. **python_magnetworkflows `magnet_type.py:74`**: accept a positive number or
   a dict of positive numbers. `measures.py:397` unchanged (passes it through).
   Bump the vendored python_magnetcooling pin.
   → verify: `loadMdata` test with a dict `pextra`.
4. **magnet-scipy `examples/numerical_commissioning.py`**: `--pextra K` (per
   magnet) and `--pextra-channel NAME=K` (appendable), written into the
   `build_mdata` entry.
   → verify: the setup stage prints an mdata with the dict.
5. **Sensitivity run** on M23072801 (insert + Bitters, `meanH`): K = 1
   everywhere vs K = 1.5 in the channels between helices and 0.5 in the bores
   (or values from the drawings). Compare U per channel (`Uw_<channel>`),
   Tout and the per-tap residuals (`benchmarks/tap_residuals.py`).
   → verify: decides whether a per-channel K is worth keeping, or whether a
   per-magnet K (already supported) is enough.

Step 1 is about 10 lines plus tests. Steps 2–4 are plumbing. Do step 5 before
deciding on a series-loss term or on storing K in MagnetDB.

## Choices to make

- **Where the values live**: mdata dict per run (proposed: no setup change,
  Pextra is Python-only), or a geometry-derived K from python_magnetgeo
  `get_params` (needs plenum areas and inlet details that the geometry model
  does not hold today).
- **Keys of the dict**: full channel name (`M23072801_H1_Channel0`, matches
  `Dh_<cname>`) or a short suffix (`Channel0`, `Slit0`). A suffix is shorter but
  ambiguous when a target has several magnets (Bitters: `M9_Bi_Slit0` and
  `M9_Be_Slit0`).
- **Series term**: add `R·Q_total²` now, or only after step 5. The per-meter
  calorimetry (above) leaves the Bitters ~20 % excess unexplained.

## Open questions

- Insert end rings/collars: how does water enter each channel (holes,
  slots, open annulus)? Are the bores fed differently from the channels
  between helices?
- Bitters: does the end plate have holes matching the cooling holes? Are the
  clearances open to the header?
- Does `L` (Zmax − Zmin, the cooled length) miss a significant unheated
  length (end pieces) that would show up as an apparent K?
