# Hydraulic indicators: temperature and load

Exploratory scripts (2026-12-04) behind the "Temperature and load" section of
[prompts/magnet_hydraulics_indicator_fix.md](../../prompts/magnet_hydraulics_indicator_fix.md).
They test which temperature or load terms the magnet hydraulic indicators
need: `ψ` = `HP − BP` at fixed pump speed (no flowmeter) and `Q/n`
(flowmeter), per loop (`H` insert, `B` Bitters).

| Script | What it does | Output (`benchmarks/results/hydraulic_temperature/`) |
|---|---|---|
| `extract.py` | steady plateaus (both pumps steady) of the pupitre files of one magnet, with `Tin`, `teb`, `Field`, currents, `Ptot`, load history (≈ 1.5 min) | `plateaus_<housing>.csv` |
| `load_test.py` | Bitter loop: does the exchanger-approach effect on `ψ` follow the field, the currents, `Ptot` or the load history? | printed |
| `flowmeter_tin.py` | both loops: `Q/n` and `ψ` vs the loop's own inlet temperature | printed |
| `common.py` | paths, plateau selection, fixed-effect fit | — |

Model: `log y = α[group] + cubic(log n) + κ·(n_other/n)² + Σ β_k·X_k`, on
plateaus at `n ≥ 2000` rpm; `100·β` is in % per unit of `X`. `group` is the
assembly, assembly × month, or assembly × day; with day groups only the
variation within a day is used.

## Results

- **No viscosity term.** `ψ` does not follow the water temperature (river
  `teb`, or Joule heating along the magnet), where viscosity would give
  about −0.15 %/K.
- **No load term (M9 Bitters, 4 327 plateaus).** `Field`, `IB`, `IH`,
  `Ptot`, force terms and the load history (EWMA, 5–120 min) do not replace
  the exchanger approach `Tin − teb`; its +0.55 %/K (assembly groups) comes
  from M9_A200220_00 (+0.90) and M9_A220118_00 (+0.62), and drops to +0.13
  (month groups) and +0.03 ± 0.015 %/K (day groups). Within a day only
  `Field` +0.08 %/T remains (≤ ±0.4 %, `Q/n` flat). `Field` in pupitre is a
  function of the currents (`≈ 1.01·IH + 0.24·IB`, rms 0.5 T).
- **Flowmeters read low with their loop's inlet temperature** (day groups),
  `ψ` flat:

  | loop | `Q/n` vs `Tin` | `ψ` vs `Tin` |
  |---|---|---|
  | M9 insert (`FlowH`, `TinH`) | −0.16 ± 0.005 %/K | 0.000 ± 0.007 |
  | M10 insert (`FlowH`, `TinH`) | −0.16 ± 0.026 %/K | 0.000 ± 0.012 |
  | M9 Bitters (`FlowB`, `TinB`) | −0.15 ± 0.005 %/K | +0.03 ± 0.01 |
  | M10 Bitters (`FlowB`, `TinB`) | +0.08 ± 0.02 %/K (not usable) | +0.17 ± 0.04 |

  Hence one term per loop on that loop's `Tin`, fitted per flowmeter from
  within-day variation, in `Q/n` and `R` only.

## Running

Run `examples/magnet_hydraulics.py` first for the magnet whose pupitre
files are used (`M9Be` for M9, `M10Bitters` for M10): `extract.py` reads
the file list from `examples/magnet_hydraulics/<magnet>/<magnet>_plateaus.csv`.
Pupitre files are loaded with python_magnetrun; use the magnetdb-duckdb-demo
venv with python_magnetrun on the path, from this directory:

```bash
P=~/github/magnetdb-duckdb-demo/.venv/bin/python
export PYTHONPATH=~/github/python_magnetrun
cd benchmarks/hydraulic_temperature
$P extract.py M9 M9Be
$P extract.py M10 M10Bitters
$P load_test.py M9
$P flowmeter_tin.py M9
$P flowmeter_tin.py M10
```

## Caveats

- `extract.py` does not run the flow-probe check
  (`magnet_scipy.flow_probe.check_flow_probe`): flowmeter faults (M10 Flow2
  dropouts since 2019) bias the M10 Bitter results.
- Across days and months the flowmeter coefficients swing widely (season,
  meter changes and faults mixed in): use the day-group values.
- The day-to-day association between the approach and the Bitter `ΔP`
  (M9_A200220_00, M9_A220118_00) is unexplained.
