"""Per-case Tout, water flow and event plots for the campaign benchmark.

For each case of one or more ``bench_campaign.py`` output directories, from the
saved run of one solver setting (default LSODA, rtol 1e-6) and the case's
experiment files; nothing is solved again:

- ``tout``: mixed outlet temperature estimated from U·I (simulated and
  measured) plus the hydraulic power ``(HP - BP) * flow`` with python_magnetcooling's ``estimate_temperature_elevation`` and
  ``mixing_temp``, against the pupitre ``Tout``. Two figures per case: raw (no
  lag) and fit (``Tout = Tin_mix + k F_tau[cTout - Tin_mix](t - L)`` fitted per
  case, parameters in the title).
- ``flow``: pump speed, flow, HP and BP measured against the case's flow params
  files over time, operating mode shaded.
- ``events``: current and voltage residuals (measured - simulated) and the
  120 Hz Archive voltage, with the pigbrother Default/Spike capture times; AUC
  of the residual around events against windows at the same current.

Figures and ``tout.csv``, ``flow.csv``, ``events.csv``, ``summary.md`` go to
``<first output dir>/cooling/``. The ``tout`` view needs python_magnetcooling.
See ``prompts/benchmark_cooling_spike_plots.md``.

Usage
-----
::

    python benchmarks/plot_campaign_cooling.py benchmarks/results/campaign \\
        benchmarks/results/campaign_C9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plot_results  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from magnet_scipy.viewer import (  # noqa: E402
    FLOW_QUANTITIES,
    _decimate,
    _provenance_run,
    _with_residuals,
    load_hydraulics,
)

GROUPS = ("GR1", "GR2")
FIT_SKIP_S = 120.0  # start of a case left out of the lag fit [s]
EVENT_HALF_S = 2.0  # half width of the window around an event [s]
EVENT_FAR_S = 10.0  # baseline windows are at least this far from any event [s]
EVENT_COLOR = {"default": "#d62728", "spike": "#eda100"}


# =============================================================================
# Case inputs
# =============================================================================


def case_inputs(case: str, info: dict, results_dir: Path, method: str, rtol: float) -> dict | None:
    """Collect the files of one benchmark case.

    Parameters
    ----------
    case : str
        Case name, e.g. ``"C0_230916-175522"``.
    info : dict
        Its entry in ``cases.json`` (``wd``, ``config``, ``tag``, ``t_start``,
        ``t_end``).
    results_dir : Path
        ``bench_campaign.py`` output directory holding ``runs/``.
    method : str
        Solver method of the run to use.
    rtol : float
        Relative tolerance of the run to use.

    Returns
    -------
    dict or None
        ``run`` (as :func:`plot_results.load_run`), ``config`` (Path),
        ``hydraulics`` (group -> :class:`~pandas.DataFrame`), ``group``
        (circuit id -> group), ``window`` (t_start, t_end) [s], ``wd``,
        ``tag``; None if the run file is missing.
    """
    npz = results_dir / "runs" / f"{plot_results.run_file_name(case, method, rtol)}.npz"
    if not npz.exists():
        return None
    wd = REPO_ROOT / info["wd"]
    config = wd / info["config"]
    run, _ = plot_results.load_run(npz)
    raw = json.loads(config.read_text())
    circuits = raw.get("circuits", [raw])  # single-circuit configs hold the circuit itself
    group = {c["circuit_id"]: c["hydraulics_csv"].rsplit("_", 1)[1][:3] for c in circuits}
    hydraulics = {
        gr: pd.read_csv(f)
        for gr in GROUPS
        if (f := wd / f"{info['tag']}_hydraulics_{gr}.csv").exists()
    }
    return {
        "run": run,
        "config": config,
        "hydraulics": hydraulics,
        "group": group,
        "window": (float(info["t_start"]), float(info["t_end"])),
        "wd": wd,
        "tag": info["tag"],
    }


def _exp(circuit: dict, quantity: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, simulated, measured) of a circuit quantity on its experimental grid."""
    return tuple(np.asarray(a, dtype=float) for a in circuit[f"{quantity}_exp"])


def _power(circuit: dict, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """U·I [W] of a circuit on its voltage grid, ``kind`` = "simulated" or "measured"."""
    tu, us, um = _exp(circuit, "voltage")
    ti, is_, im = _exp(circuit, "current")
    u, i = (us, is_) if kind == "simulated" else (um, im)
    return tu, np.clip(u * np.interp(tu, ti, i), 0.0, None)


# =============================================================================
# Tout
# =============================================================================


def _lowpass(y: np.ndarray, tau: float, dt: float) -> np.ndarray:
    """First-order low-pass filter on a uniform grid of step dt."""
    if tau <= 1e-6:
        return y
    a = 1.0 - np.exp(-dt / tau)
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = out[i - 1] + a * (y[i] - out[i - 1])
    return out


def calorimetric_tout(inp: dict, kind: str) -> pd.DataFrame:
    """Mixed outlet temperature from U·I and pump work, on the pupitre time grid of the case window.

    The power heating each group's water is ``U·I + P_hyd``, with
    ``P_hyd = (HP - BP) * flow`` the hydraulic power dissipated by friction
    between the pressure taps (measured pupitre hydraulics), as in
    ``examples/energy_balance.py``.

    Parameters
    ----------
    inp : dict
        Output of :func:`case_inputs`.
    kind : str
        ``"simulated"`` or ``"measured"`` U·I.

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``time`` [s], ``tout`` (pupitre) [°C], ``tin_mix`` (flow-weighted
        inlet) [°C], ``ctout`` (estimate) [°C]. An idle magnet adds only its
        ``P_hyd``; its water still enters the mix.
    """
    from python_magnetcooling.heatexchanger_primary import (
        estimate_temperature_elevation,
        mixing_temp,
    )

    t0, t1 = inp["window"]
    h = {gr: df[(df["time"] >= t0) & (df["time"] <= t1)].reset_index(drop=True)
         for gr, df in inp["hydraulics"].items()}
    t = h["GR1"]["time"].to_numpy()
    outlet = {}
    for gr, df in h.items():
        power = np.zeros(len(df))
        for c in inp["run"]["circuits"]:
            if inp["group"].get(c["id"]) == gr:
                tp, p = _power(c, kind)
                power = np.interp(df["time"].to_numpy(), tp, p, left=0.0, right=0.0)
        power = power + 1e2 * (df["hp"] - df["bp"]).to_numpy() * df["flow"].to_numpy()  # bar·l/s -> W
        tin = df["tin"].to_numpy(float)
        out = tin.copy()
        for k in np.flatnonzero((power > 1e3) & (df["flow"].to_numpy() > 0)):
            out[k] = estimate_temperature_elevation(
                power[k], df["flow"].iat[k] * 1e-3, tin[k], df["bp"].iat[k], df["hp"].iat[k]
            )
        outlet[gr] = out
    q1, q2, bp = h["GR1"]["flow"].to_numpy(), h["GR2"]["flow"].to_numpy(), h["GR1"]["bp"].to_numpy()
    def mix(a, b, p, ta, tb):
        """Mixed outlet; a circuit without flow (pumps off) does not take part."""
        if a > 0 and b > 0:
            return mixing_temp(a, p, ta, b, p, tb)
        return ta if a > 0 else tb if b > 0 else np.nan

    ctout = np.array([mix(*row) for row in zip(q1, q2, bp, outlet["GR1"], outlet["GR2"])])
    tin_mix = (q1 * h["GR1"]["tin"] + q2 * h["GR2"]["tin"]).to_numpy() / (q1 + q2)
    return pd.DataFrame({"time": t, "tout": h["GR1"]["tout"].to_numpy(),
                         "tin_mix": tin_mix, "ctout": ctout})


def fit_tout_lag(df: pd.DataFrame) -> dict:
    """Fit ``Tout = Tin_mix + k F_tau[cTout - Tin_mix](t - L)`` on one case.

    Parameters
    ----------
    df : :class:`~pandas.DataFrame`
        Output of :func:`calorimetric_tout`.

    Returns
    -------
    dict
        ``L`` [s], ``k``, ``tau`` [s], ``rmse_raw`` and ``rmse_fit`` [K],
        ``model`` (fitted Tout on ``df.time``) [°C]; the first ``FIT_SKIP_S``
        seconds are left out of both RMSEs.
    """
    d = df.dropna()
    t, meas, tin, est = (d[c].to_numpy() for c in ("time", "tout", "tin_mix", "ctout"))
    tg = np.arange(t[0], t[-1] + 1e-9, 1.0)
    rise = np.interp(tg, t, est - tin)
    win = t >= t[0] + FIT_SKIP_S

    def model(p):
        shifted = np.interp(t, tg + p[0], _lowpass(rise, p[2], 1.0), left=0.0)
        return tin + p[1] * shifted

    r = least_squares(lambda p: (model(p) - meas)[win], [40.0, 0.9, 20.0],
                      bounds=([0.0, 0.5, 0.0], [200.0, 1.5, 300.0]))
    fitted = np.interp(df["time"], t, model(r.x))
    return {"L": r.x[0], "k": r.x[1], "tau": r.x[2],
            "rmse_raw": float(np.sqrt(np.mean((est - meas)[win] ** 2))),
            "rmse_fit": float(np.sqrt(np.mean((model(r.x) - meas)[win] ** 2))),
            "model": fitted}


def plot_tout(case: str, est: dict[str, pd.DataFrame], fits: dict[str, dict], out: Path) -> list[Path]:
    """Write ``<case>_tout_raw.png`` and ``<case>_tout_fit.png``.

    Parameters
    ----------
    case : str
        Case name.
    est : dict
        ``kind`` -> output of :func:`calorimetric_tout`.
    fits : dict
        ``kind`` -> output of :func:`fit_tout_lag`.
    out : Path
        Directory of the PNGs.

    Returns
    -------
    list of Path
        PNG files written.
    """
    style = {"simulated": (plot_results.SIM, "cTout from simulated U·I"),
             "measured": ("#1baf7a", "cTout from measured U·I")}
    ref = next(iter(est.values()))
    paths = []
    for view in ("raw", "fit"):
        fig, (ax, ax_e) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]})
        ax.plot(ref["time"], ref["tout"], color=plot_results.MEAS, lw=1.5, label="Tout measured")
        ax.plot(ref["time"], ref["tin_mix"], color=plot_results.AUX, lw=1, ls="--", label="Tin (mixed)")
        heads = []
        for kind, df in est.items():
            color, label = style[kind]
            f = fits[kind]
            y = df["ctout"] if view == "raw" else f["model"]
            ax.plot(df["time"], y, color=color, lw=1.2, label=label)
            ax_e.plot(df["time"], y - df["tout"], color=color, lw=1)
            heads.append(f"{kind}: RMSE {f['rmse_raw']:.2f} K" if view == "raw" else
                         f"{kind}: L={f['L']:.0f} s, k={f['k']:.3f}, τ={f['tau']:.0f} s, "
                         f"RMSE {f['rmse_fit']:.2f} K")
        ax_e.axhline(0, color=plot_results.AUX, lw=0.8)
        ax.set_ylabel("temperature [°C]")
        ax_e.set_ylabel("estimate − measured [K]")
        ax_e.set_xlabel("time [s]")
        what = "no lag" if view == "raw" else "Tin + k·F_τ[cTout − Tin](t − L), fitted"
        ax.set_title(f"{case} — Tout, {what}\n" + "; ".join(heads), fontsize=10)
        for a in (ax, ax_e):
            plot_results._style(a)
        fig.tight_layout()
        path = out / f"{case}_tout_{view}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


# =============================================================================
# Flow params
# =============================================================================


def plot_flow(case: str, inp: dict, threshold: float, out: Path) -> tuple[Path, list[dict]]:
    """Measured hydraulics vs flow params over time; write ``<case>_flow.png``.

    Parameters
    ----------
    case : str
        Case name.
    inp : dict
        Output of :func:`case_inputs`.
    threshold : float
        Samples with |I| at or below this current [A] are left out of the RMS.
    out : Path
        Directory of the PNG.

    Returns
    -------
    Path
        PNG written.
    list of dict
        One row per circuit and quantity: bias and RMS (model - measured).
    """
    t0, t1 = inp["window"]
    records = load_hydraulics([inp["config"]])
    fig, axes = plt.subplots(len(FLOW_QUANTITIES), len(records), figsize=(8 * len(records), 10),
                             sharex=True, squeeze=False)
    rows = []
    for k, r in enumerate(records):
        d = _with_residuals(r)
        d = d[(d["time"] >= t0) & (d["time"] <= t1)]
        used = d["current"].abs() > threshold
        for ax, (q, label) in zip(axes[:, k], FLOW_QUANTITIES.items()):
            model = d[q] + d[f"res_{q}"]
            res = d.loc[used, f"res_{q}"]
            rms = float(np.sqrt(np.mean(res**2))) if len(res) else np.nan
            rows.append({"case": case, "circuit": r.circuit, "quantity": q, "n": int(used.sum()),
                         "bias": float(res.mean()) if len(res) else np.nan, "rms": rms})
            ax.plot(d["time"], d[q], color=plot_results.MEAS, lw=1, label="measured")
            ax.plot(d["time"], model, color=plot_results.SIM, lw=1.2,
                    label=f"{Path(r.params_file).name}: RMS {rms:.3g}")
            # Shade samples that are not ECO (NORMAL or rest).
            other = (d["mode"] != "ECO").to_numpy()
            ax.fill_between(d["time"], 0, 1, where=other, color=plot_results.AUX, alpha=0.12,
                            transform=ax.get_xaxis_transform(), label="not ECO", step="mid")
            ax.set_ylabel(label)
            plot_results._style(ax)
        axes[0, k].set_title(f"{r.circuit} (|I| > {threshold:g} A in RMS)", fontsize=10)
        axes[-1, k].set_xlabel("time [s]")
    fig.suptitle(f"{case} — water flow params vs measured hydraulics", fontsize=12)
    fig.tight_layout()
    path = out / f"{case}_flow.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path, rows


# =============================================================================
# Events
# =============================================================================


def event_intervals(prov: dict, cache: Path) -> pd.DataFrame:
    """Capture intervals of the run's Default/Spike TDMS files on the simulation time axis.

    The file name holds the time the file was written, i.e. the end of the
    capture (a Default capture lasts 90 s, a Spike capture 1 s); the TDMS
    ``wf_start_time`` and length give the interval itself.

    Parameters
    ----------
    prov : dict
        Run entry of ``provenance.json`` (``window_utc``, ``default``,
        ``spike``, file paths relative to the records root).
    cache : Path
        CSV caching the intervals (reading the metadata of hundreds of files
        on the records mount is slow).

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``kind`` ("default"/"spike"), ``start``, ``end`` [s], ``file``.
    """
    if cache.exists():
        return pd.read_csv(cache)
    from nptdms import TdmsFile

    root = Path.home() / "LNCMIG-Data/records"
    t0 = pd.Timestamp(prov["window_utc"][0])
    rows = []
    for kind in ("default", "spike"):
        for f in prov.get(kind) or []:
            ch = next(c for g in TdmsFile.read_metadata(root / f).groups() for c in g.channels())
            start = (pd.Timestamp(ch.properties["wf_start_time"]) - t0).total_seconds()
            length = ch.properties["wf_increment"] * ch.properties["wf_samples"]
            rows.append({"kind": kind, "start": start, "end": start + length, "file": Path(f).name})
    df = pd.DataFrame(rows, columns=["kind", "start", "end", "file"])
    df.to_csv(cache, index=False)
    return df


def _deviation(t: np.ndarray, x: np.ndarray, median_s: float) -> np.ndarray:
    """|x - rolling median over median_s|."""
    dt = float(np.median(np.diff(t)))
    w = max(3, int(round(median_s / dt)) | 1)
    return np.abs(x - pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy())


def _interval_scores(t: np.ndarray, dev: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    """max of dev within each [start - EVENT_HALF_S, end + EVENT_HALF_S] (NaN if no sample)."""
    out = np.full(len(intervals), np.nan)
    for j, (a, b) in enumerate(intervals):
        i0, i1 = np.searchsorted(t, [a - EVENT_HALF_S, b + EVENT_HALF_S])
        if i1 > i0:
            out[j] = dev[i0:i1].max()
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that an event window scores above a baseline window (0.5 = chance)."""
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def matched_baseline(t: np.ndarray, current: np.ndarray, intervals: np.ndarray, rng,
                     per_event: int = 20, match_current: bool = True) -> np.ndarray:
    """Baseline intervals at the same current as the event intervals, away from all of them.

    Parameters
    ----------
    t : :class:`~numpy.ndarray`
        Time grid [s].
    current : :class:`~numpy.ndarray`
        |I| on ``t`` [A].
    intervals : :class:`~numpy.ndarray`
        Event intervals, shape (n, 2), [s].
    rng : :class:`numpy.random.Generator`
        Random generator.
    per_event : int
        Baseline intervals drawn per event.
    match_current : bool
        If False, any current is accepted (only the distance to events and
        the interval length are kept).

    Returns
    -------
    :class:`~numpy.ndarray`
        Intervals (m, 2) [s] of the same length as the event they are drawn
        for, centred where |I| is within max(5 %, 200 A) of the current at the
        event centre, inside the record, and not overlapping any event
        interval widened by ``EVENT_FAR_S``.
    """
    lo, hi = intervals[:, 0] - EVENT_FAR_S, intervals[:, 1] + EVENT_FAR_S
    clear_by_half: dict[float, np.ndarray] = {}
    out = []
    for a, b in intervals:
        half = round((b - a) / 2, 3)
        if half not in clear_by_half:
            # Centres whose interval of this length would overlap an event.
            clear = (t - half >= t[0]) & (t + half <= t[-1])
            for i0, i1 in zip(np.searchsorted(t, lo - half), np.searchsorted(t, hi + half)):
                clear[i0:i1] = False
            clear_by_half[half] = clear
        clear = clear_by_half[half]
        ie = np.interp((a + b) / 2, t, current)
        same = np.abs(current - ie) <= max(0.05 * ie, 200.0) if match_current else True
        ok = np.flatnonzero(clear & same)
        if len(ok):
            centres = t[rng.choice(ok, size=per_event)]
            out.append(np.stack([centres - half, centres + half], axis=1))
    return np.concatenate(out) if out else np.empty((0, 2))


def plot_events(case: str, inp: dict, out: Path, rng) -> tuple[Path | None, list[dict]]:
    """Residuals and Archive voltage with event lines; write ``<case>_events.png``.

    Parameters
    ----------
    case : str
        Case name.
    inp : dict
        Output of :func:`case_inputs`.
    out : Path
        Directory of the PNG.
    rng : :class:`numpy.random.Generator`
        Random generator for the baseline windows.

    Returns
    -------
    Path or None
        PNG written, None if the case has no Default/Spike event.
    list of dict
        One row per circuit, signal and event kind: number of events, median
        scores and AUC against the current-matched baseline. A score is the
        largest |x - rolling median| over the capture interval +/-
        ``EVENT_HALF_S``.
    """
    prov = _provenance_run(inp["config"])
    if not prov or not (prov.get("default") or prov.get("spike")):
        return None, []
    ev = event_intervals(prov, out / f"{case}_event_intervals.csv")
    t0, t1 = inp["window"]
    ev = ev[(ev["end"] >= t0) & (ev["start"] <= t1)]
    if ev.empty:
        return None, []
    kinds = {k: ev.loc[ev["kind"] == k, ["start", "end"]].to_numpy(float)
             for k in ("default", "spike")}
    circuits = inp["run"]["circuits"]
    signals = []
    for c in circuits:
        for q, unit in (("current", "A"), ("voltage", "V")):
            t, sim, meas = _exp(c, q)
            signals.append((c["id"], f"{q} residual (meas − sim) [{unit}]", t, meas - sim, 5.0,
                            _exp(c, "current")))
        arc = inp["wd"] / f"{inp['tag']}_archive_U_{inp['group'][c['id']]}.csv"
        if arc.exists():
            a = pd.read_csv(arc)
            signals.append((c["id"], "Archive 120 Hz voltage [V]", a["time"].to_numpy(),
                            a["voltage"].to_numpy(), 0.25, _exp(c, "current")))

    fig, axes = plt.subplots(len(signals), 1, figsize=(13, 2.6 * len(signals)), sharex=True,
                             squeeze=False)
    rows = []
    for ax, (cid, label, t, x, med, (ti, _, im)) in zip(axes[:, 0], signals):
        td, xd = _decimate(t, x, 40000)
        ax.plot(td, xd, color=plot_results.SIM, lw=0.6)
        dev = _deviation(t, x, med)
        for kind, iv in kinds.items():
            if len(iv):
                if kind == "default":
                    for k, (a, b) in enumerate(iv):
                        ax.axvspan(a, b, color=EVENT_COLOR[kind], alpha=0.15, lw=0,
                                   label=f"{kind} capture ({len(iv)})" if k == 0 else None)
                else:
                    ax.vlines(iv[:, 0], 0, 1, transform=ax.get_xaxis_transform(),
                              color=EVENT_COLOR[kind], lw=0.6, alpha=0.5,
                              label=f"{kind} capture ({len(iv)})")
                base, baseline = matched_baseline(ti, np.abs(im), iv, rng), "same current"
                if not len(base):  # e.g. events only at the top of the run's last ramp
                    base = matched_baseline(ti, np.abs(im), iv, rng, match_current=False)
                    baseline = "any current"
                sp = _interval_scores(t, dev, iv)
                bl = _interval_scores(t, dev, base)
                rows.append({"case": case, "circuit": cid, "signal": label, "kind": kind,
                             "baseline": baseline,
                             "n_events": len(iv), "n_baseline": int(np.sum(~np.isnan(bl))),
                             "median_event": float(np.nanmedian(sp)),
                             "median_baseline": float(np.nanmedian(bl)) if len(bl) else np.nan,
                             "auc": _auc(sp, bl)})
        aucs = ", ".join(f"{r['kind']} AUC {r['auc']:.2f}" for r in rows
                         if r["circuit"] == cid and r["signal"] == label)
        ax.set_title(f"{cid} — {label}   ({aucs})", fontsize=9)
        plot_results._style(ax)
    axes[-1, 0].set_xlabel("time [s]")
    fig.suptitle(f"{case} — residuals and Archive voltage at Default/Spike captures", fontsize=12)
    fig.tight_layout()
    path = out / f"{case}_events.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path, rows


# =============================================================================
# Driver
# =============================================================================


def main(argv: list[str] | None = None) -> int:
    """Write the per-case figures and tables.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results", type=Path, nargs="+", help="bench_campaign.py output directories")
    p.add_argument("--method", default="LSODA")
    p.add_argument("--rtol", type=float, default=1e-6)
    p.add_argument("--views", nargs="+", default=["tout", "flow", "events"],
                   choices=["tout", "flow", "events"])
    p.add_argument("--cases", nargs="+", help="only these case names")
    p.add_argument("--threshold", type=float, default=300.0, help="flow RMS: ignore |I| below [A]")
    a = p.parse_args(argv)

    out = a.results[0] / "cooling"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tables = {"tout": [], "flow": [], "events": []}
    for results in a.results:
        for case, info in json.loads((results / "cases.json").read_text()).items():
            if a.cases and case not in a.cases:
                continue
            inp = case_inputs(case, info, results, a.method, a.rtol)
            if inp is None:
                print(f"{case}: no {a.method} rtol={a.rtol:g} run, skipped")
                continue
            if "tout" in a.views:
                est = {k: calorimetric_tout(inp, k) for k in ("simulated", "measured")}
                fits = {k: fit_tout_lag(df) for k, df in est.items()}
                plot_tout(case, est, fits, out)
                tables["tout"] += [{"case": case, "power": k,
                                    **{m: f[m] for m in ("rmse_raw", "L", "k", "tau", "rmse_fit")}}
                                   for k, f in fits.items()]
            if "flow" in a.views:
                tables["flow"] += plot_flow(case, inp, a.threshold, out)[1]
            if "events" in a.views:
                tables["events"] += plot_events(case, inp, out, rng)[1]
            _write_tables(tables, out, f"{a.method} rtol={a.rtol:g}")  # after each case
            print(f"{case}: done", flush=True)

    print(f"-> {out}")
    return 0


def _write_tables(tables: dict[str, list[dict]], out: Path, setting: str) -> None:
    """Write ``<view>.csv`` and ``summary.md`` from the rows collected so far."""
    lines = [f"# Campaign cases: Tout, water flow, events ({setting})", ""]
    for name, rows in tables.items():
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(out / f"{name}.csv", index=False)
            lines += [f"## {name}", "", df.to_markdown(index=False, floatfmt=".3g"), ""]
    (out / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
