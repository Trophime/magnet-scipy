# M9 campaign presentation: scripts and deck source

Scripts used to produce the figures and numbers of the presentation “M9 campaign: fast simulation and anomaly
detection” (November 2026), and the deck’s source. A second, shorter deck on the status of magnet-scipy is
described in [magnet-scipy status deck](#magnet-scipy-status-deck) at the end.

The presentation makes three claims, each checked on the 23 benchmark runs of the M23072801 campaign
(`examples/M9_M23072801_C*`):

1. the simulations are very fast;
2. the quality of the predictions is measured;
3. deviations from the predictions reveal anomalies.

It then covers the weak points and perspectives, including M8 with an eddy-current screen.

## Contents

| File | What it does | Output |
|---|---|---|
| `rerun_references.py` | Recomputes the 8 reference solutions that failed at Radau rtol = atol = 1e-10 (long runs, the C7 trip), with rtol 1e-9, atol 1e-6 (Radau, then LSODA if needed). Solves only the references; cached by `bench_solvers._reference_samples`. | `benchmarks/results/campaign/references/*.json` |
| `rebuild_campaign_tables.py` | Rebuilds `performance.csv`, `accuracy.csv` and `summary.md` of the campaign benchmark from `campaign.log`, `runs/*.npz` and the cached references, after the run was stopped before C8. Merges C9 (`campaign_C9`) and lists the reference used per run. Solves nothing. | `benchmarks/results/campaign/{performance,accuracy}.csv`, `summary.md` |
| `add_tin_tout.py` | One-off: adds `tin`/`tout` columns to the existing campaign hydraulics CSVs, after checking row alignment against the pupitre. `examples/build_M23072801_campaign.py` now writes them itself. | `examples/M9_M23072801_C*/<tag>_hydraulics_GR*.csv` |
| `add_idle_hydraulics.py` | One-off: writes the idle group’s hydraulics CSV for single-circuit runs (C1, Bitters alone), needed to mix Tout. The builder now writes both groups. | `examples/M9_M23072801_C1_low_field/<tag>_hydraulics_GR1.csv` |
| `presentation_charts.py` | Two charts: voltage RMSE / full scale per run, insert vs Bitters; flow bias (model − measured) per run over time, which shows the insert’s mid-2024 shift. | `presentation/voltage_nrmse_per_case.png`, `flow_bias_over_time.png` |
| `spike_feasibility.py` | First test on C9: are the spikes visible in the 120 Hz Archive, the 1 Hz Overview or the model residual (AUC vs random windows)? Uses the file-name capture times; superseded by the `events` view of `plot_campaign_cooling.py`. | printed table |
| `residual_scan.py` | Scans every run for current/voltage residual excursions (8 robust standard deviations from a 31 s rolling median, floors 20 A / 2 V). Each episode is classified: in a Default/Spike capture, at a reference corner, or unexplained. | `presentation/residual_excursions.csv` |
| `stops_figure.py` | The two mid-ramp fast stops found by the scan (C1_231012, C1_231013): current and voltage, predicted vs measured, free-decay time constant. | `presentation/fast_stops.png` |
| `spike_zoom.py` | Finds the largest C9 spike on tap `Interne7` (scans the 936 captures; choice cached in `spike_zoom_choice.json`). Draws the insert voltage predicted vs measured at 1 Hz, 120 Hz and 4.8 kHz, and the tap at 4.8 kHz vs 120 Hz; Archive values drawn as 8.3 ms block means. | `presentation/spike_zoom.png` |
| `decimation_check.py` | Checks how the 120 Hz Archive is derived from the 4.8 kHz data on four C9 captures: one sample in 40, or the mean of 40. Result: mean of the 40 samples starting at the Archive timestamp, to a few mV. | printed table |
| `tap_spike_test.py` | Per-tap spike test on C9, without a model: each Archive channel of `Tensions_Aimant` vs its 0.25 s rolling median; capture windows vs 1 s windows at the same current (AUC), and the share of spikes above the level of 0.1 % false alarms. Also finds the spike tap of each capture at 4.8 kHz. | `presentation/tap_spike_test.csv`, `tap_spike_test_events.csv` |
| `deck/project/` | The deck’s source (Slides artifact type): `deck.json` (index), `deck.css`, one HTML file per slide with its speaker notes in `<aside>`. Images point to `/_blob/<id>` assets that exist only in the published deck; the PNGs above are their sources. | — |

`presentation/` stands for `benchmarks/results/campaign/presentation/`.

Scripts used by the presentation that live elsewhere in the repository:

- `benchmarks/bench_campaign.py`, `benchmarks/bench_solvers.py`: the solver benchmark (wall time, steps, accuracy vs
  measurements and vs the reference). Voltage tables added to `summary.md` for the presentation.
- `benchmarks/plot_results.py`: per-run plots, work-precision plot, and `plot_references` (reference solution and
  the deviation of each method).
- `benchmarks/plot_campaign_cooling.py`: per run, the views `tout` (calorimetric Tout raw and with a fitted lag),
  `flow` (water flow params vs measured hydraulics) and `events` (residuals around Default/Spike capture intervals
  read from the TDMS files, AUC against windows at the same current). Writes `benchmarks/results/campaign/cooling/`.
- `benchmarks/screen_scaling.py`: solver scaling with the number of eddy-current screen loops (perspective; see
  `prompts/screen_scaling_solvers.md`).

## Order to regenerate

From the repository root:

```bash
# 1. Benchmark (long: over 4 h on one core with the reference solves; C8 has no reference current)
python benchmarks/bench_campaign.py
python benchmarks/bench_campaign.py --runs 240804-091254 --rtol 1e-6 1e-8 --timeout 7200 \
    --output-dir benchmarks/results/campaign_C9
python slides/rerun_references.py            # only if references failed at 1e-10
python slides/rebuild_campaign_tables.py     # only if the campaign run was stopped early
python benchmarks/plot_results.py benchmarks/results/campaign

# 2. Per-run Tout, flow and event figures (needs python_magnetcooling and nptdms)
python benchmarks/plot_campaign_cooling.py benchmarks/results/campaign benchmarks/results/campaign_C9

# 3. Presentation figures
python slides/presentation_charts.py
python slides/residual_scan.py
python slides/stops_figure.py
python slides/spike_zoom.py                  # needs the event intervals from step 2
python slides/decimation_check.py            # needs spike_zoom_choice.json
PYTHONPATH=. python slides/tap_spike_test.py # imports benchmarks/plot_campaign_cooling.py
```

## Requirements

- **Environment:** magnet-scipy’s environment, plus:
  - `python_magnetcooling` (Tout estimation, fitting);
  - `nptdms` (`tdms` extra; Spike captures and Archive);
  - `duckdb` (only for `add_*.py`, which import the campaign builder).

  The demo environment of magnetdb-duckdb-demo has all of them; with it, use
  `PYTHONPATH=<magnet-scipy root>` if magnet-scipy is not installed.
- **Data:** `rerun_references.py`, `rebuild_campaign_tables.py`, `presentation_charts.py`, `residual_scan.py` and
  `stops_figure.py` use only files in the repository and benchmark results. `spike_zoom.py`, `decimation_check.py`,
  `tap_spike_test.py`, the `events` view of
  `plot_campaign_cooling.py` and `add_*.py` read the raw records under `~/LNCMIG-Data/records` (TDMS captures and
  Archive, pupitre files).
- **Fixed settings:** solver setting LSODA, rtol 1e-6 for all figures.

## Notes on the numbers

- **Event times:** the Default/Spike capture files are named after the end of the capture (a Default lasts 90 s,
  a Spike 1 s). Event intervals come from the TDMS `wf_start_time` and length, not from the file name
  (`prompts/benchmark_cooling_spike_plots.md`).
- **Archive rule:** each 120 Hz Archive value is the mean of the 40 samples at 4.8 kHz starting at its timestamp
  (`decimation_check.py`). A spike reaches the Archive as its net area over 8.3 ms; a dip followed by a peak
  largely cancels.
- **Time bases:** the pupitre clock differs from the pigbrother clock by about 8.4 s. The Tout fit absorbs it in
  its lag L.
- **Start-up transient:** `residual_scan.py` flags one sample at t = 0 in every run. That is the simulated PID’s
  start-up transient, a model artefact; leave out the first seconds.
- **Plan:** `prompts/benchmark_cooling_spike_plots.md` holds the plan and findings behind these figures.

## magnet-scipy status deck

Five slides on the package (November 2026): goals, what is done, first results on M9, one C4 run as an example,
and what is next. The text comes from `ROADMAP.md` and from the M9 campaign deck above; only the example slide has
figures and numbers of its own.

| File | What it does | Output |
|---|---|---|
| `c4_example_figure.py` | For one run (default `C4_230915-200701`, LSODA, rtol 1e-6): measured vs simulated voltage of the insert and of the Bitters, with the residual; measured Tout vs the estimate from the simulated U·I after the lag/gain fit of `plot_campaign_cooling.py`. Solves nothing. `--case` picks another run. | `presentation/<case>_voltage.png`, `<case>_tout.png` |
| `status_deck/project/` | The deck’s source, same layout as `deck/project/`. The two images of the example slide point to `/_blob/<id>` assets of the published deck; the PNGs above are their sources. | — |

To regenerate the figures, from the repository root:

```bash
PYTHONPATH=~/github/python_magnetcooling \
    uv run --no-sync --with iapws --with pint --with ht python slides/c4_example_figure.py
```

`--with` adds python_magnetcooling’s dependencies for this run only, without changing `.venv`. In the demo
environment of magnetdb-duckdb-demo, plain `python slides/c4_example_figure.py` works.

Notes on the example slide:

- **Bias** in the voltage titles: mean of (simulated − measured) over the whole run [V], the `bias_exp` of
  `accuracy.csv`. It includes the idle stretches at 0 V, so the offset on the plateaus is larger (insert about
  +2.5 V, Bitters up to about +9 V at the highest current).
- **Timing:** 41 825 s simulated in 276.5 s of wall time (`wall_s_median` of `performance.csv`, one repeat), 151×
  faster than real time. Below the campaign’s 180× because the 0.1 s step cap sets the step count on long runs.
- **Tout:** this run is the worst of the 23 for Tout (0.51 K, median 0.21 K). On the three C4 runs the lag fit
  settles at L = 0 s, against about 21 s on C0: to check.

## M9 cooling energy balance deck

Nine slides (November 2026) on the energy balance model of `examples/energy_balance.py`: the cooling circuit
(schematic), where the electrical power goes (with `P_hyd = Σ (HP_i − BP)·Flow_i`), the hot- and cold-side equations
of the main heat exchanger, the Tout fit, the inputs and assumptions, the balance on the C4 long plateaus, the
conclusions and the hypotheses to close the balance. The source is in `energy_deck/project/`, same layout as
`deck/project/`.

Images are `/_blob/<id>` assets of the published deck. Their sources:

| Slide | Asset | Source |
|---|---|---|
| `tout` | `966667008fd7e863213697d59aeebf7e` | `benchmarks/results/campaign/cooling/C0_230916-175522_tout_raw.png` |
| `tout` | `9aea353471fc957308cf7963b0462634` | `benchmarks/results/campaign/cooling/C0_230916-175522_tout_fit.png` |
| `energy` | `dbedc020afccfff617fc7dc2416ffe02` | `benchmarks/results/campaign/cooling/energy/C4_240715-090712_energy.png` |

The Tout figures and numbers include `P_hyd` in the estimate (U·I + (HP − BP)·flow).

Numbers come from:

```bash
# C4 energy balance, magnet and exchanger sides (needs nptdms and the records under ~/LNCMIG-Data/records)
python benchmarks/energy_balance_campaign.py examples/M9_M23072801_C4_long_plateaus
# Tout fit on the 23 runs
python benchmarks/plot_campaign_cooling.py benchmarks/results/campaign benchmarks/results/campaign_C9 --views tout
```

The cold-side check (gain and offset fit, `C4_cold_side_check.csv`) was a one-off script, not kept in the repository.

## Weekly findings deck

Fifteen slides on the findings of 30 November – 4 December 2026, in three parts: energy balance, pigbrother clock and
hydraulics (definitions used by `examples/magnet_hydraulics.py`, then the diagnosis, then the cooling model). The
source is in `weekly_deck/project/`, same layout as `deck/project/`.

Images are `/_blob/<id>` assets of the published deck. `weekly_figures.py` writes their sources in
`benchmarks/results/weekly_deck/`:

| Slide | Asset | Source |
|---|---|---|
| `clock-drift` | `bd6aa266ed57b4d5e196f2d56255181b` | `clock_drift.png` |
| `clock-history` | `27912f225bf5d6e9665d31b1786867c2` | `clock_history.png` |
| `diag-m9bitters` | `8bbe876d1e7e2bfc09e9a5365532af6a` | `m9bitters.png` |
| `diag-inserts` | `f5dc5f3926e081aee3b3c91ed404b09b` | `inserts.png` |

```bash
python slides/weekly_figures.py   # needs only pandas and matplotlib
```

It reads tables that are not in git, to be produced first:

- `benchmarks/results/clock_alignment/`: `survey.py` and `pupitre_survey.py` (both periods), see
  `benchmarks/clock_alignment/README.md`;
- `examples/magnet_hydraulics/<magnet>/<magnet>_indicators.csv`: `examples/magnet_hydraulics.py --magnet <magnet>` for
  M9Bitters, M23072801 and M25032101.

Other numbers: the energy balance slides reuse those of the energy balance deck above; the table of Bitter sets comes
from `examples/magnet_hydraulics.py --part M9Be` (`M9Be_fits_per_assembly.csv`); the corrections table from
`benchmarks/hydraulic_temperature/README.md` and `R_C` in `examples/magnet_hydraulics.py`.
