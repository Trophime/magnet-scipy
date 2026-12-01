"""Rebuild the reference from PSCR_DAC_RAMP_{RATE,REF} / PSCR_DAC_START lines; compare to Overview.

Exploratory script kept for the records (2026-11-28); see prompts/dmesg_reference.md.
A ``dmesg<D>.dmesg`` file holds day D-1. Outputs go to benchmarks/results/dmesg_reference/.

Example (C7 230919, session with kernel uptime ≈ 1154030 s at magnet start)
-------
::

    python benchmarks/dmesg_reference.py \\
        ~/LNCMIG-Data/records/srv-data-install/M9/dmesg2023.09.20.dmesg \\
        examples/M9_M23072801_C7_default_events 230919-190811 1842 1154030
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def parse(dmesg: Path) -> pd.DataFrame:
    """Ramp commands: run time [s] (PSCR time / 1000), target [A], rate [A/s], kernel uptime [s]."""
    rows, rate, ref, beat = [], None, None, None
    for line in dmesg.read_text(errors="replace").splitlines():
        m = re.match(r"\[\s*([\d.]+)\]\s+(.*)", line)
        if not m:
            if re.match(r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) ", line):
                beat = pd.to_datetime(line.replace(" CEST", "").replace(" CET", ""), format="%a %b %d %H:%M:%S %Y")
            continue
        up, msg = float(m[1]), m[2]
        if (g := re.match(r"PSCR_DAC_RAMP_RATE : ([-\d.]+)", msg)):
            rate = float(g[1])
        elif (g := re.match(r"PSCR_DAC_RAMP_REF : ([-\d.]+)", msg)):
            ref = float(g[1])
        elif (g := re.match(r"PSCR_DAC_START - time : (\d+)", msg)):
            rows.append(dict(t=int(g[1]) / 1000, target=ref, rate=rate, uptime=up, last_beat=beat))
    return pd.DataFrame(rows)


def build(cmds: pd.DataFrame, t: np.ndarray, start: float = 0.0) -> np.ndarray:
    """Piecewise-linear reference [A]: from the current value, ramp to target at rate."""
    knots_t, knots_y = [0.0], [start]
    for _, c in cmds.iterrows():
        y0 = np.interp(c.t, knots_t, knots_y)  # value when the command arrives
        keep = [i for i, tk in enumerate(knots_t) if tk < c.t]  # drop the superseded ramp end
        knots_t = [knots_t[i] for i in keep] + [c.t, c.t + abs(c.target - y0) / c.rate]
        knots_y = [knots_y[i] for i in keep] + [y0, c.target]
    knots_t.append(t[-1] + 1e6); knots_y.append(knots_y[-1])
    return np.interp(t, knots_t, knots_y)


if __name__ == "__main__":
    dmesg, wd, tag, t_end = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
    cmds = parse(dmesg)
    cmds["u0"] = (cmds.uptime - cmds.t).round(-1)  # kernel uptime at magnet start: one value per session
    print(cmds.groupby("u0").agg(n=("t", "size"), first_beat=("last_beat", "first"), t_max=("t", "max")))
    u0 = float(sys.argv[5]) if len(sys.argv) > 5 else cmds.u0.iloc[0]
    cmds = cmds[(abs(cmds.u0 - u0) < 20) & cmds.t.between(0, t_end)]
    print(cmds.to_string(index=False))
    out = Path(__file__).resolve().parent / "results" / "dmesg_reference"
    out.mkdir(parents=True, exist_ok=True)
    for gr in ("GR1", "GR2"):
        d = pd.read_csv(wd / f"{tag}_reference_{gr}.csv")
        tt, yy = d["time"].to_numpy(), d["current"].to_numpy()
        rec = build(cmds, tt)
        on = yy > 100
        ratio = yy[on] / np.maximum(rec[on], 1)
        print(f"\n{gr}: measured ref max {yy.max():.1f} A, rebuilt max {rec.max():.1f} A")
        print(f"  ratio measured/rebuilt where ref>100 A: median {np.median(ratio):.4f}, "
              f"p5 {np.percentile(ratio, 5):.4f}, p95 {np.percentile(ratio, 95):.4f}")
        k = np.median(ratio)
        err = yy - k * rec
        print(f"  after scaling by {k:.4f}: bias {err.mean():+.2f} A, RMSE {np.sqrt((err**2).mean()):.2f} A, "
              f"max |err| {np.abs(err).max():.1f} A at t={tt[np.argmax(np.abs(err))]:.1f} s")
        # best time shift
        shifts = np.arange(-3, 3.01, 0.05)
        e = [np.sqrt(np.mean((yy - k * build(cmds.assign(t=cmds.t + s), tt)) ** 2)) for s in shifts]
        print(f"  best shift {shifts[int(np.argmin(e))]:+.2f} s -> RMSE {min(e):.2f} A")
        pd.DataFrame(dict(time=tt, measured=yy, rebuilt=k * rec)).to_csv(
            out / f"{tag}_ref_{gr}_dmesg.csv", index=False)
