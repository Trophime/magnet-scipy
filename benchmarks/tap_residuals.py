"""Per-tap residuals of the M23072801 campaign: do voltage taps detect deviations better?

For every run of a ``bench_campaign.py`` output (one method/rtol), each voltage
tap k of M9_A230801_00 is predicted from the simulated circuit currents:

    U_k = R_k(I, Tin)·I + M[k, H]·dI_H/dt + M[k, B]·dI_B/dt

with ``M[k, c]`` the paired magnettools matrix summed over the labels of
circuit c, and ``R_k`` the FE element tables (``R_14Helices.csv``,
``R_M9Bitters_18MW.csv``). The measured taps come from the Overview files
(1 Hz) listed in each group's ``provenance.json``.

Channels: the 9 taps (7 insert helix pairs, Bi, Be) and the 2 circuits
(H = Σ insert taps, B = Σ Bitter taps), so that tap and circuit detection
are compared on the same prediction.

Residuals:

- ``r`` = measured − predicted from the simulation;
- ``c`` = measured − predicted from the measured currents (model-free
  consistency residual: sensor or element issue, not a solver/PID one).

Calibration: per channel, ``r ≈ a + b·U_R + g·U_L`` (offset, resistance and
inductance scales; g absorbs flux picked up by the tap wiring) is
fitted on the calibration runs (default: the C0 anchors) and removed from
every run. Thresholds are set separately on plateaus and on ramps (ramp:
|dI/dt| > ``--ramp-rate`` within ± ``--ramp-margin`` s). Detection works on the
calibrated residual minus a rolling median
(``--detrend`` s), which removes the slow thermal mismatch but keeps
step-like or short deviations.

Outputs in ``<runs-dir>/../taps/``:

- ``channels.csv``: per run and channel, white noise and detrended residual
  spread (raw and calibrated) [V];
- ``sensitivity.csv``: per element, the smallest relative resistance change
  detectable on its own tap and on its circuit sum, and the gain, with a
  Gaussian ``--k`` σ threshold and with the empirical threshold;
- ``events.csv``: windows where a channel exceeds its threshold (calibrated,
  detrended residual; threshold = ``--quantile`` of |residual| over the
  normal runs, so every channel has the same false-alarm rate), with the
  channels involved (peak / threshold) and the regime (ramp or plateau);
- ``sensitivity.png`` and ``events_<case>.png`` for the runs given in
  ``--plot-runs``.

Requires ``nptdms``, ``numpy``, ``pandas`` and ``matplotlib`` (e.g. the
magnetdb-duckdb-demo venv).

Example
-------
::

    ../magnetdb-duckdb-demo/.venv/bin/python benchmarks/tap_residuals.py \\
        benchmarks/results/campaign_newL/runs --plot-runs 230919-190811 240804-091254
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
DATA = EXAMPLES / "M9_M23072801"

# tap channel -> (matrix label, circuit, R table column)
TAPS = {
    "Interne1": ("H1H2", "H", "R_H1H2[ohm]"),
    "Interne2": ("H3H4", "H", "R_H3H4[ohm]"),
    "Interne3": ("H5H6", "H", "R_H5H6[ohm]"),
    "Interne4": ("H7H8", "H", "R_H7H8[ohm]"),
    "Interne5": ("H9H10", "H", "R_H9H10[ohm]"),
    "Interne6": ("H11H12", "H", "R_H11H12[ohm]"),
    "Interne7": ("H13H14", "H", "R_H13H14[ohm]"),
    "Externe1": ("B1", "B", "R_M9_Bi[ohm]"),
    "Externe2": ("B2", "B", "R_M9_Be[ohm]"),
}
CIRCUIT_ID = {"H": "M23072801", "B": "M9Bitters_18MW"}
GR = {"H": "GR1", "B": "GR2"}


# --------------------------------------------------------------------------- inputs


class ElementResistance:
    """R_k(I, Tw_input) [ohm] from an FE element table (linear in I, then in Tw_input)."""

    def __init__(self, table: pd.DataFrame, column: str):
        self.temps = np.sort(table["Tw_input[C]"].unique())
        self.curves = []
        for temp in self.temps:
            sub = table[table["Tw_input[C]"] == temp].sort_values("I[A]")
            self.curves.append((sub["I[A]"].to_numpy(), sub[column].to_numpy()))

    def __call__(self, current: np.ndarray, tin: np.ndarray) -> np.ndarray:
        """Evaluate R [ohm] at current [A] and inlet temperature [°C] (clamped to the table)."""
        i = np.abs(np.asarray(current, dtype=float))
        t = np.clip(np.asarray(tin, dtype=float), self.temps[0], self.temps[-1])
        per_t = np.array([np.interp(i, x, y) for x, y in self.curves])
        k = np.clip(np.searchsorted(self.temps, t) - 1, 0, len(self.temps) - 2)
        w = (t - self.temps[k]) / (self.temps[k + 1] - self.temps[k])
        cols = np.arange(per_t.shape[1])
        return (1 - w) * per_t[k, cols] + w * per_t[k + 1, cols]


def circuit_coupling(matrix_csv: Path) -> pd.DataFrame:
    """M[k, c] [H]: the paired matrix summed over the labels of each circuit."""
    m = pd.read_csv(matrix_csv, index_col=0)
    groups = {c: [lab for lab in m.columns if lab.startswith(c)] for c in ("H", "B")}
    return pd.DataFrame({c: m[labels].sum(axis=1) for c, labels in groups.items()})


def _channel(tdms: TdmsFile, group: str, name: str) -> np.ndarray | None:
    """Read a channel (space or underscore spelling), or None if absent."""
    names = [c.name for c in tdms[group].channels()]
    for cand in (name, name.replace(" ", "_")):
        if cand in names:
            return tdms[group][cand][:]
    return None


def load_taps(run: dict, data_root: Path, t: np.ndarray) -> dict[str, np.ndarray]:
    """Measured taps [V] on the time grid t [s] (0 = start of the record window).

    Parameters
    ----------
    run : dict
        Entry of ``provenance.json["runs"]`` (``overview``, ``window_utc``).
    data_root : Path
        Root of the records tree (``~/LNCMIG-Data/records``).
    t : numpy.ndarray
        Target time grid [s].

    Returns
    -------
    dict
        Tap name -> voltage [V] (NaN outside the Overview files).
    """
    t0 = np.datetime64(pd.Timestamp(run["window_utc"][0]).to_datetime64(), "us")
    out = {tap: np.full_like(t, np.nan) for tap in TAPS}
    for rel in run.get("overview", []):
        with TdmsFile.open(data_root / rel) as tdms:
            for tap in TAPS:
                y = _channel(tdms, "Tensions_Aimant", tap)
                if y is None:
                    continue
                ch = [c for c in tdms["Tensions_Aimant"].channels() if c.name in (tap, tap.replace(" ", "_"))][0]
                start = np.datetime64(ch.properties["wf_start_time"], "us")
                inc = float(ch.properties["wf_increment"])
                tt = (start - t0) / np.timedelta64(1, "s") + inc * np.arange(len(y))
                inside = (t >= tt[0]) & (t <= tt[-1])
                out[tap][inside] = np.interp(t[inside], tt, y)
    return out


def _tin(path: Path, t: np.ndarray, default: float = 14.0) -> np.ndarray:
    """Inlet temperature [°C] on t, from a time,temperature CSV."""
    if not path.exists():
        return np.full_like(t, default)
    d = pd.read_csv(path)
    return np.interp(t, d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy())


# --------------------------------------------------------------------------- statistics


def robust_sigma(x: np.ndarray) -> float:
    """1.4826 × median absolute deviation, NaNs ignored."""
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def white_noise(x: np.ndarray) -> float:
    """Noise of a slowly varying signal: robust sigma of its first difference / √2."""
    return robust_sigma(np.diff(x)) / np.sqrt(2)


def detrend(x: np.ndarray, width: int) -> np.ndarray:
    """x minus its centred rolling median over width samples."""
    return x - pd.Series(x).rolling(width, center=True, min_periods=1).median().to_numpy()


# --------------------------------------------------------------------------- per run


def analyse_run(case: str, npz: Path, wd: Path, run: dict, args, coupling, resist) -> dict:
    """Predicted and measured channels of one run on its 1 Hz grid."""
    z = np.load(npz, allow_pickle=True)
    circuits = [c for c, cid in CIRCUIT_ID.items() if f"{cid}/exp_current_time" in z.files]
    t = z[f"{CIRCUIT_ID[circuits[0]]}/exp_current_time"]
    tag = case.split("_", 1)[1]
    sim, meas, dsim, dmeas, tin = {}, {}, {}, {}, {}
    for c in ("H", "B"):
        cid = CIRCUIT_ID[c]
        if c in circuits:
            fine_t, fine_i = z["time"], z[f"{cid}/current"]
            sim[c] = np.interp(t, fine_t, fine_i)
            dsim[c] = np.interp(t, fine_t, np.gradient(fine_i, fine_t))
            meas[c] = z[f"{cid}/exp_current_measured"]
            dmeas[c] = np.gradient(meas[c], t)
        else:
            sim[c] = meas[c] = dsim[c] = dmeas[c] = np.zeros_like(t)
        tin[c] = _tin(wd / f"{tag}_Tin_{GR[c]}.csv", t)

    taps = load_taps(run, args.data_root, t)
    channels = {}
    for tap, (label, c, _col) in TAPS.items():
        if c not in circuits:
            continue
        r_fn = resist[tap]
        u_r_sim = r_fn(sim[c], tin[c]) * sim[c]
        u_r_meas = r_fn(meas[c], tin[c]) * meas[c]
        u_l_sim = coupling.loc[label, "H"] * dsim["H"] + coupling.loc[label, "B"] * dsim["B"]
        u_l_meas = coupling.loc[label, "H"] * dmeas["H"] + coupling.loc[label, "B"] * dmeas["B"]
        channels[tap] = dict(circuit=c, measured=taps[tap], u_r=u_r_sim, u_l=u_l_sim,
                             pred=u_r_sim + u_l_sim, pred_meas=u_r_meas + u_l_meas)
    for c in circuits:
        members = [k for k, v in channels.items() if v["circuit"] == c]
        channels[c] = {key: sum(channels[k][key] for k in members)
                       for key in ("measured", "u_r", "u_l", "pred", "pred_meas")}
        channels[c]["circuit"] = c
    on = {c: np.abs(meas[c]) > args.i_min for c in circuits}
    rate = np.max([np.abs(dmeas[c]) for c in circuits], axis=0)
    # ramp: dI/dt above the limit within ±ramp_margin s (corners included)
    ramp = pd.Series(rate > args.ramp_rate).rolling(2 * args.ramp_margin + 1, center=True,
                                                    min_periods=1).max().to_numpy().astype(bool)
    return dict(case=case, t=t, channels=channels, on=on, current=meas, rate=rate, ramp=ramp)


def calibrate(runs: list[dict]) -> dict[str, tuple[float, float, float]]:
    """Per channel calibration r = a + b·U_R + g·U_L over the given runs.

    Parameters
    ----------
    runs : list of dict
        Runs from :func:`analyse_run` (the calibration runs).

    Returns
    -------
    dict
        Channel -> (offset a [V], resistance scale b, inductance scale g).
    """
    coef = {}
    for name in list(TAPS) + ["H", "B"]:
        xs, ys = [], []
        for run in runs:
            ch = run["channels"].get(name)
            if ch is None:
                continue
            on = run["on"][ch["circuit"]] & np.isfinite(ch["measured"])
            xs.append(np.vstack([np.ones(on.sum()), ch["u_r"][on], ch["u_l"][on]]).T)
            ys.append((ch["measured"] - ch["pred"])[on])
        if xs:
            coef[name] = tuple(np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0])
    return coef


def residuals(run: dict, coef: dict, width: int) -> dict[str, dict[str, np.ndarray]]:
    """Raw, calibrated and detrended-calibrated residuals per channel [V] (NaN when off)."""
    out = {}
    for name, ch in run["channels"].items():
        on = run["on"][ch["circuit"]]
        raw = np.where(on, ch["measured"] - ch["pred"], np.nan)
        a, b, g = coef.get(name, (0.0, 0.0, 0.0))
        correction = a + b * ch["u_r"] + g * ch["u_l"]
        cal = raw - correction
        cons = np.where(on, ch["measured"] - ch["pred_meas"], np.nan) - correction
        filled = np.where(np.isfinite(cal), cal, 0.0)
        out[name] = dict(raw=raw, cal=cal, det=np.where(on, detrend(filled, width), np.nan),
                         cons=cons)
    return out


def flag_windows(t: np.ndarray, res: dict, threshold: dict, merge: float, ramp: np.ndarray) -> list[dict]:
    """Windows where |detrended calibrated residual| > threshold, merged across channels.

    Parameters
    ----------
    t : numpy.ndarray
        Time grid [s].
    res : dict
        Residuals per channel (:func:`residuals`).
    threshold : dict
        Detection threshold per channel [V]: ``{"plateau": ..., "ramp": ...}``.
    merge : float
        Flagged samples closer than this are one window [s].
    ramp : numpy.ndarray
        True on ramps (and around their corners).

    Returns
    -------
    list of dict
        One entry per window: times, channels with their peak / threshold, labels.
    """
    limit = {name: np.where(ramp, threshold[name]["ramp"], threshold[name]["plateau"])
             for name in res if name in threshold}
    flags = {name: np.abs(res[name]["det"]) > limit[name] for name in limit}
    any_flag = np.zeros_like(t, dtype=bool)
    for f in flags.values():
        any_flag |= np.nan_to_num(f, nan=False).astype(bool)
    idx = np.where(any_flag)[0]
    windows = []
    if not len(idx):
        return windows
    start = prev = idx[0]
    for i in list(idx[1:]) + [None]:
        if i is not None and t[i] - t[prev] <= merge:
            prev = i
            continue
        sl = slice(start, prev + 1)
        chans = {name: float(np.nanmax(np.abs(res[name]["det"][sl]) / limit[name][sl]))
                 for name, f in flags.items() if np.any(f[sl])}
        windows.append(dict(t_start=float(t[start]), t_end=float(t[prev]),
                            regime="ramp" if ramp[sl].any() else "plateau",
                            channels=";".join(f"{n}:{v:.1f}" for n, v in sorted(chans.items(), key=lambda x: -x[1])),
                            taps_only=all(n in TAPS for n in chans),
                            circuit_flag=any(n in ("H", "B") for n in chans)))
        if i is not None:
            start = prev = i
    return windows


# --------------------------------------------------------------------------- plots

# categorical slots 1-3 of the dataviz reference palette (validated, light mode)
MEASURED, PREDICTED, ERROR = "#2a78d6", "#eb6834", "#1baf7a"


def plot_tap_comparison(run: dict, path: Path) -> None:
    """Predicted and measured voltage of every tap of a run, with the error on a second axis.

    One panel per tap. Left axis: measured and predicted voltage [V]; right
    axis: error = measured − predicted [V]. The prediction is the model's
    own (simulated currents, matrix, R tables), without calibration, so the
    error shows the actual mismatch. Samples where the tap's circuit is off
    are not drawn.

    Parameters
    ----------
    run : dict
        Run from :func:`analyse_run`.
    path : Path
        PNG file to write.
    """
    import matplotlib.pyplot as plt

    taps = [tap for tap in TAPS if tap in run["channels"]]
    fig, axes = plt.subplots(len(taps), 1, figsize=(12, 2.1 * len(taps) + 0.8), sharex=True,
                             constrained_layout=True, squeeze=False)
    t = run["t"]
    handles = None
    for ax, tap in zip(axes[:, 0], taps, strict=True):
        ch = run["channels"][tap]
        on = run["on"][ch["circuit"]]
        measured = np.where(on, ch["measured"], np.nan)
        predicted = np.where(on, ch["pred"], np.nan)
        error = measured - predicted
        h1, = ax.plot(t, measured, color=MEASURED, lw=1.0, label="measured")
        h2, = ax.plot(t, predicted, color=PREDICTED, lw=1.0, label="predicted")
        ax.set_ylabel(f"{tap} ({TAPS[tap][0]})\nU [V]", fontsize=8)
        ax.grid(color="0.9", lw=0.5)
        ax.tick_params(labelsize=7)
        ax2 = ax.twinx()
        h3, = ax2.plot(t, error, color=ERROR, lw=0.8, ls="--", label="error = measured − predicted")
        ax2.axhline(0, color="0.6", lw=0.5)
        ax2.set_ylabel("error [V]", fontsize=8)
        ax2.tick_params(labelsize=7)
        rms = np.sqrt(np.nanmean(error**2)) if np.isfinite(error).any() else np.nan
        ax.set_title(f"{tap} = {TAPS[tap][0]}: error rms {rms:.2f} V", fontsize=8, loc="left")
        handles = [h1, h2, h3]
    axes[-1, 0].set_xlabel("t [s]")
    fig.legend(handles=handles, loc="outside upper right", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{run['case']}: voltage taps, predicted from the simulated currents (uncalibrated)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_dir", type=Path, help="bench_campaign.py runs/ directory")
    parser.add_argument("--method", default="LSODA")
    parser.add_argument("--rtol", default="1e-06")
    parser.add_argument("--data-root", type=Path, default=Path("~/LNCMIG-Data/records").expanduser())
    parser.add_argument("--matrix", type=Path, default=DATA / "M9_A230801_00_inductances_pairs.csv")
    parser.add_argument("--r-insert", type=Path, default=DATA / "R_14Helices.csv")
    parser.add_argument("--r-bitters", type=Path, default=DATA / "R_M9Bitters_18MW.csv")
    parser.add_argument("--calib-groups", nargs="+", default=["C0"], help="groups used for calibration")
    parser.add_argument("--normal-groups", nargs="+", default=["C0", "C1", "C2", "C3", "C4", "C5", "C6"],
                        help="groups used for the noise thresholds")
    parser.add_argument("--i-min", type=float, default=1000.0, help="circuit on when |I| > i_min [A]")
    parser.add_argument("--detrend", type=int, default=61, help="rolling median width [samples = s]")
    parser.add_argument("--k", type=float, default=5.0, help="σ multiple for the Gaussian sensitivity")
    parser.add_argument("--ramp-rate", type=float, default=5.0, help="ramp when |dI/dt| > this [A/s]")
    parser.add_argument("--ramp-margin", type=int, default=5, help="ramp label extended by ± [s]")
    parser.add_argument("--quantile", type=float, default=0.9999,
                        help="detection threshold: this quantile of |residual| over the normal runs")
    parser.add_argument("--merge", type=float, default=5.0, help="merge flagged samples closer than [s]")
    parser.add_argument("--plot-runs", nargs="*", default=[], help="run tags to plot")
    parser.add_argument("--plot-taps", action="store_true",
                        help="write taps_<case>.png for every run: predicted/measured per tap, error on y2")
    args = parser.parse_args(argv)

    out_dir = args.runs_dir.parent / "taps"
    out_dir.mkdir(exist_ok=True)
    coupling = circuit_coupling(args.matrix)
    tables = {"H": pd.read_csv(args.r_insert), "B": pd.read_csv(args.r_bitters)}
    resist = {tap: ElementResistance(tables[c], col) for tap, (_l, c, col) in TAPS.items()}

    runs = []
    for npz in sorted(args.runs_dir.glob(f"*_{args.method}_rtol{args.rtol}.npz")):
        case = re.sub(rf"_{args.method}_rtol.*$", "", npz.name)
        group, tag = case.split("_", 1)
        wd = next(EXAMPLES.glob(f"M9_M23072801_{group}_*"))
        prov = json.loads((wd / "provenance.json").read_text())
        run = next(r for r in prov["runs"].values() if r["tag"] == tag)
        if not run.get("overview"):
            print(f"{case}: no Overview file (signals from {run.get('signals_from')}), skipped")
            continue
        runs.append(analyse_run(case, npz, wd, run, args, coupling, resist))
        print(f"{case}: {len(runs[-1]['t'])} s, channels {list(runs[-1]['channels'])}")

    coef = calibrate([r for r in runs if r["case"].split("_")[0] in args.calib_groups])
    print("calibration r = a + b·U_R + g·U_L (a [V], b, g):",
          ", ".join(f"{n} {a:+.2f}/{b:+.3f}/{g:+.2f}" for n, (a, b, g) in coef.items()))

    rows, res_all = [], {}
    for run in runs:
        res = residuals(run, coef, args.detrend)
        res_all[run["case"]] = res
        for name, r in res.items():
            on = np.isfinite(r["raw"])
            if not on.any():
                continue
            rows.append(dict(case=run["case"], channel=name, n_on=int(on.sum()),
                             white_noise=white_noise(run["channels"][name]["measured"][on]),
                             raw_rms=float(np.sqrt(np.nanmean(r["raw"] ** 2))),
                             cal_rms=float(np.sqrt(np.nanmean(r["cal"] ** 2))),
                             det_sigma=robust_sigma(r["det"]),
                             cons_sigma=robust_sigma(detrend(np.nan_to_num(r["cons"]), args.detrend)[on])))
    chan = pd.DataFrame(rows)
    chan.to_csv(out_dir / "channels.csv", index=False)

    normal = chan[chan["case"].str.split("_").str[0].isin(args.normal_groups)]
    sigma = normal.groupby("channel")["det_sigma"].median().to_dict()
    normal_cases = set(normal["case"])
    pooled = {}
    for run in runs:
        if run["case"] not in normal_cases:
            continue
        for name, r in res_all[run["case"]].items():
            ok = np.isfinite(r["det"])
            for regime, mask in (("plateau", ~run["ramp"]), ("ramp", run["ramp"])):
                pooled.setdefault(name, {}).setdefault(regime, []).append(np.abs(r["det"][ok & mask]))
    threshold = {name: {regime: float(np.quantile(np.concatenate(v), args.quantile)) for regime, v in d.items()}
                 for name, d in pooled.items()}

    # sensitivity: smallest ΔR/R of element k detectable at k·σ, own tap vs circuit sum
    i_nom = {"H": 26000.0, "B": 17000.0}
    r_nom = {tap: float(resist[tap](np.array([i_nom[c]]), np.array([14.0]))[0]) for tap, (_l, c, _r) in TAPS.items()}
    sens = []
    for tap, (label, c, _r) in TAPS.items():
        u = r_nom[tap] * i_nom[c]
        sens.append(dict(tap=tap, element=label, circuit=c, U_nominal_V=u,
                         sigma_tap_V=sigma.get(tap), sigma_circuit_V=sigma.get(c),
                         dR_min_tap=args.k * sigma.get(tap, np.nan) / u,
                         dR_min_circuit=args.k * sigma.get(c, np.nan) / u,
                         gain=sigma.get(c, np.nan) / sigma.get(tap, np.nan),
                         thr_tap_V=threshold[tap]["plateau"], thr_circuit_V=threshold[c]["plateau"],
                         dR_min_tap_q=threshold[tap]["plateau"] / u,
                         dR_min_circuit_q=threshold[c]["plateau"] / u,
                         gain_q=threshold[c]["plateau"] / threshold[tap]["plateau"],
                         thr_tap_ramp_V=threshold[tap]["ramp"], thr_circuit_ramp_V=threshold[c]["ramp"],
                         gain_q_ramp=threshold[c]["ramp"] / threshold[tap]["ramp"]))
    sens = pd.DataFrame(sens)
    sens.to_csv(out_dir / "sensitivity.csv", index=False)
    print("\nsensitivity, I_H = {:.0f} A, I_B = {:.0f} A: Gaussian {:.0f}σ (σ = median detrended spread)"
          " and empirical on plateaus / ramps (quantile {} of |residual| over the normal runs,"
          " same false-alarm rate on every channel):".format(i_nom["H"], i_nom["B"], args.k, args.quantile))
    print(sens.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    events = []
    for run in runs:
        for w in flag_windows(run["t"], res_all[run["case"]], threshold, args.merge, run["ramp"]):
            events.append(dict(case=run["case"], **w))
    events = pd.DataFrame(events)
    events.to_csv(out_dir / "events.csv", index=False)
    if len(events):
        events["hours"] = events["case"].map({r["case"]: len(r["t"]) / 3600 for r in runs})
        summary = events.groupby("case").agg(windows=("t_start", "size"),
                                             taps_only=("taps_only", "sum"),
                                             with_circuit=("circuit_flag", "sum"),
                                             on_ramps=("regime", lambda x: int((x == "ramp").sum())),
                                             hours=("hours", "first"))
        print("\nflagged windows per run (taps_only: seen on a tap, not on its circuit sum):")
        print(summary.to_string())

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    x = np.arange(len(sens))
    ax.bar(x - 0.2, 100 * sens["dR_min_tap_q"], 0.4, label="own tap")
    ax.bar(x + 0.2, 100 * sens["dR_min_circuit_q"], 0.4, label="circuit sum")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{a}\n{b}" for a, b in zip(sens["tap"], sens["element"], strict=True)], fontsize=8)
    ax.set_ylabel(f"smallest detectable ΔR/R [%]\n(threshold: quantile {args.quantile} of |residual|)")
    ax.set_title("Element resistance change: detection on its tap vs on the circuit sum")
    ax.legend()
    fig.savefig(out_dir / "sensitivity.png", dpi=120)
    plt.close(fig)

    for run in runs:
        if run["case"].split("_", 1)[1] not in args.plot_runs:
            continue
        res = res_all[run["case"]]
        names = [n for n in list(TAPS) + ["H", "B"] if n in res]
        fig, axes = plt.subplots(len(names), 1, figsize=(11, 1.3 * len(names)), sharex=True,
                                 constrained_layout=True)
        for ax, name in zip(axes, names, strict=True):
            limit = np.where(run["ramp"], threshold[name]["ramp"], threshold[name]["plateau"])
            ax.plot(run["t"], res[name]["det"] / limit, lw=0.6)
            ax.axhline(1, color="r", lw=0.5)
            ax.axhline(-1, color="r", lw=0.5)
            ax.set_ylabel(name, fontsize=8)
        axes[-1].set_xlabel("t [s]")
        fig.suptitle(f"{run['case']}: calibrated, detrended residual / threshold (red: ±1)")
        fig.savefig(out_dir / f"events_{run['case']}.png", dpi=110)
        plt.close(fig)
    if args.plot_taps:
        for run in runs:
            plot_tap_comparison(run, out_dir / f"taps_{run['case']}.png")
        print(f"{len(runs)} tap figures (taps_<case>.png)")
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
