"""Rebuild GR1/GR2 reference currents of a pupitre-only run from the PSCR dmesg log.

The pupitre dmesg logs one master ramp command per operator action
(``PSCR_DAC_RAMP_RATE`` [A/s], ``PSCR_DAC_RAMP_REF`` [A], ``PSCR_DAC_START - time``
[ms since program start]). Each GR current is a fixed two-segment linear function of
that command, with a knee shared by both GRs (step 24 of the field table on
M23072801). The commands give the times, targets and rates; the knee, the four
slopes and the clock offset are fitted on the run's own measured pupitre currents
(6 parameters for the whole run). See ``prompts/dmesg_reference.md``.

Cirrus rectifier logs would give the per-converter references directly, but the raw
copy starts 2025-03-20: none for the M23072801 campaign.

Reads ``provenance.json`` and ``<tag>_measured_I_GR*.csv`` of a case directory built by
``build_M23072801_campaign.py``. Writes next to them, leaving the measured-current
fallback untouched:

- ``<tag>_reference_dmesg_GR*.csv``: rebuilt reference [A] on the fallback time grid;
- ``circuits-<tag>-dmesg.json``: the run config with ``reference_csv`` pointing to them;
- ``<tag>_reference_dmesg.json``: dmesg files, commands, fitted parameters, errors.

Example
-------
::

    python examples/build_dmesg_reference.py examples/M9_M23072801_C8_pupitre_only
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

GROUPS = ("GR1", "GR2")
SITE_TZ = "Europe/Paris"  # dmesg heartbeats and pupitre are local time
# PSCR time 0 is the program start; the pupitre file is stamped ~6-7 s later (5.7-22.5 s vs Cirrus,
# M9 2026). The 5-min `date` lines do not bound the clock: kernel lines reach the file up to ~10 min late.
T0_PRIOR_S = -7.0  # run time of PSCR time 0 [s]
T0_SEARCH_S = 180.0  # half width of the coarse offset search [s]
SESSION_MARGIN = pd.Timedelta(minutes=15)
SESSION_GAP_S = 5.0  # uptime - PSCR time is constant (±0.1 s) within one program session
BEAT = re.compile(r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) ")
LINE = re.compile(r"\[\s*([\d.]+)\]\s+(.*)")


def parse_dmesg(paths: list[Path]) -> pd.DataFrame:
    """Extract the PSCR ramp commands from pupitre dmesg files.

    Parameters
    ----------
    paths : list of Path
        ``dmesg<YYYY.MM.DD>.dmesg`` files in time order (a file holds the previous day).

    Returns
    -------
    :class:`~pandas.DataFrame`
        One row per ``PSCR_DAC_START``: ``t_pscr`` [s] since program start, ``target`` [A],
        ``rate`` [A/s], kernel ``uptime`` [s], ``beat`` (local time of the preceding
        heartbeat, within ~10 min of the emission time) and ``session`` (int).
    """
    rows, rate, ref, beat = [], None, None, None
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            m = LINE.match(line)
            if not m:
                if BEAT.match(line):
                    beat = pd.to_datetime(re.sub(r" CES?T", "", line), format="%a %b %d %H:%M:%S %Y")
                continue
            msg = m[2]
            if g := re.match(r"PSCR_DAC_RAMP_RATE : ([-\d.]+)", msg):
                rate = float(g[1])
            elif g := re.match(r"PSCR_DAC_RAMP_REF : ([-\d.]+)", msg):
                ref = float(g[1])
            elif g := re.match(r"PSCR_DAC_START - time : (\d+)", msg):
                rows.append(dict(t_pscr=int(g[1]) / 1000, target=ref, rate=rate, uptime=float(m[1]), beat=beat))
    cmds = pd.DataFrame(rows)
    u0 = cmds.uptime - cmds.t_pscr
    cmds["session"] = (u0.diff().abs() > SESSION_GAP_S).cumsum()
    return cmds


def ramp_profile(t_cmd: np.ndarray, target: np.ndarray, rate: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Piecewise-linear command [A]: each command ramps from the current value to its target.

    Parameters
    ----------
    t_cmd, target, rate : :class:`~numpy.ndarray`
        Command times [s], targets [A] and rates [A/s], sorted by time. A new command
        replaces the unfinished ramp.
    t : :class:`~numpy.ndarray`
        Output times [s]. The command is 0 A before the first command.

    Returns
    -------
    :class:`~numpy.ndarray`
        Command [A] at ``t``.
    """
    kt, ky = [-1e12], [0.0]
    for tc, x, r in zip(t_cmd, target, rate):
        y0 = np.interp(tc, kt, ky)
        keep = [i for i, tk in enumerate(kt) if tk < tc]
        kt = [kt[i] for i in keep] + [tc, tc + abs(x - y0) / r]
        ky = [ky[i] for i in keep] + [y0, x]
    return np.interp(t, kt + [1e12], ky + [ky[-1]])


def gr_map(x: np.ndarray, knee: float, below: float, above: float) -> np.ndarray:
    """GR current [A] from the master command ``x`` [A]: slope ``below`` up to ``knee``, ``above`` after."""
    return np.where(x < knee, below * x, below * knee + above * (x - knee))


def fit_map(x: np.ndarray, y: dict[str, np.ndarray]) -> np.ndarray:
    """Least-squares knee [A] and (below, above) slopes per GR; returns [knee, b1, a1, b2, a2]."""
    def res(p):
        return np.concatenate([gr_map(x, p[0], *p[1 + 2 * k:3 + 2 * k]) - y[g] for k, g in enumerate(GROUPS)])
    knee0 = 0.65 * x.max()
    p0 = [knee0] + [v for g in GROUPS for v in (y[g].max() / x.max(),) * 2]
    return least_squares(res, p0, bounds=([0.05 * x.max()] + [0] * 4, [x.max()] + [np.inf] * 4)).x


def _rmse(cmds: pd.DataFrame, t0: float, t: np.ndarray, y: dict[str, np.ndarray]) -> tuple[float, np.ndarray]:
    """Joint RMSE [A] of the fitted map for a clock offset t0 (run time of PSCR time 0) [s]."""
    x = ramp_profile(cmds.t_pscr.to_numpy() + t0, cmds.target.to_numpy(), cmds.rate.to_numpy(), t)
    p = fit_map(x, y)
    e = np.concatenate([gr_map(x, p[0], *p[1 + 2 * k:3 + 2 * k]) - y[g] for k, g in enumerate(GROUPS)])
    return float(np.sqrt(np.mean(e**2))), p


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wd", type=Path, help="case directory (with provenance.json)")
    args = parser.parse_args()
    prov = json.loads((args.wd / "provenance.json").read_text())

    for run_name, run in prov["runs"].items():
        tag = run["tag"]
        start, end = (pd.Timestamp(s).tz_localize("UTC").tz_convert(SITE_TZ).tz_localize(None)
                      for s in run["window_utc"])
        pupitre = Path(prov["data_root"]).expanduser() / run["pupitre"]
        days = pd.date_range(start.normalize(), end.normalize()) + pd.Timedelta(days=1)
        paths = [pupitre.parent / f"dmesg{d:%Y.%m.%d}.dmesg" for d in days]
        paths = [p for p in paths if p.exists()]
        cmds = parse_dmesg(paths) if paths else pd.DataFrame()
        if not cmds.empty:  # session(s) with commands inside the run window
            inside = cmds.beat.between(start, end + SESSION_MARGIN)
            cmds = cmds[cmds.session.isin(cmds.session[inside].unique())].reset_index(drop=True)
        if cmds.empty or cmds.session.nunique() != 1:
            print(f"{run_name}: {len(cmds)} commands in {cmds.session.nunique() if len(cmds) else 0} sessions"
                  f" from {[p.name for p in paths]}, skipped")
            continue

        y = {g: pd.read_csv(args.wd / f"{tag}_measured_I_{g}.csv") for g in GROUPS}
        t = y["GR1"]["time"].to_numpy(float)
        y = {g: np.interp(t, d["time"], d["current"]) for g, d in y.items()}

        # Clock offset: coarse search around the prior on every 5th sample, then 0.1 s steps.
        grid = np.arange(T0_PRIOR_S - T0_SEARCH_S, T0_PRIOR_S + T0_SEARCH_S + 1, 2.0)
        sub = {g: v[::5] for g, v in y.items()}
        coarse = [_rmse(cmds, t0, t[::5], sub)[0] for t0 in grid]
        t00 = grid[int(np.argmin(coarse))]
        fine = np.arange(t00 - 2.0, t00 + 2.0001, 0.1)
        errs = [_rmse(cmds, t0, t, y) for t0 in fine]
        k = int(np.argmin([e for e, _ in errs]))
        t0, p = float(fine[k]), errs[k][1]

        x = ramp_profile(cmds.t_pscr.to_numpy() + t0, cmds.target.to_numpy(), cmds.rate.to_numpy(), t)
        report = dict(
            run=run_name, dmesg=[str(p_) for p_ in paths], n_commands=len(cmds),
            t0_s=round(t0, 2), t0_search_s=[grid[0], grid[-1]],
            coarse_rmse_A=dict(best=round(min(coarse), 1), median=round(float(np.median(coarse)), 1)),
            knee_A=round(p[0], 2), map={}, errors={},
            note="run time = PSCR time + t0; GR = below*x up to knee, then above; fitted on measured_I",
            commands=cmds.assign(t_run=cmds.t_pscr + t0, beat=cmds.beat.astype(str))
                         [["t_run", "t_pscr", "target", "rate", "uptime", "beat"]].to_dict("records"),
        )
        cfg = json.loads((args.wd / run["config"]).read_text())
        for i, g in enumerate(GROUPS):
            below, above = p[1 + 2 * i:3 + 2 * i]
            ref = gr_map(x, p[0], below, above)
            e = y[g] - ref
            report["map"][g] = dict(below=round(below, 5), above=round(above, 5))
            report["errors"][g] = dict(bias_A=round(e.mean(), 1), rmse_A=round(np.sqrt(np.mean(e**2)), 1),
                                       max_abs_A=round(np.abs(e).max(), 1),
                                       t_max_abs_s=float(t[np.argmax(np.abs(e))]))
            fallback = pd.read_csv(args.wd / f"{tag}_reference_{g}.csv")
            name = f"{tag}_reference_dmesg_{g}.csv"
            pd.DataFrame({"time": fallback["time"],
                          "current": np.interp(fallback["time"], t, ref)}).to_csv(
                args.wd / name, index=False, float_format="%.6g")
            cfg["circuits"][i]["reference_csv"] = name
        cfg["name"] += "-dmesg"
        (args.wd / f"circuits-{tag}-dmesg.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (args.wd / f"{tag}_reference_dmesg.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "commands"}, indent=1))


if __name__ == "__main__":
    main()
