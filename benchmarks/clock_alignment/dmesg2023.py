"""pigbrother Overview Référence ramps vs dmesg PSCR_DAC_RAMP_REF commands (uptime), M9 2023 (no Cirrus).

Exploratory script kept for the records (2026-12-03); see the "Clocks" section of
prompts/event_root_cause_classification.md.

Ramp starts in Référence_A1-A4 are matched to dmesg commands by the most frequent difference
(pigbrother ramp start, drift-corrected) - kernel uptime; then pb_time = c + (1 + beta) * uptime is fitted
on the matched pairs. Result: beta = +0.171 ... +0.177 % on 19-20 Sept 2023 (same as the 2025-2026
Cirrus survey); after the 0.1732 % correction the residual drift is within ±0.07 s/h and the
uptime -> pigbrother constant is the same on both days to 0.1 s.
Writes dmesg2023_pairs.csv to benchmarks/results/clock_alignment/.

Usage::

    python benchmarks/clock_alignment/dmesg2023.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmesg_reference import parse  # noqa: E402

from common import OUT, PIGBROTHER, PUPITRE  # noqa: E402

PUP = PUPITRE / "M9"
PB = PIGBROTHER / "M9" / "Overview"
DRIFT = 6.235 / 3600  # pigbrother sample clock, from the Cirrus survey


def ramp_starts(path: Path) -> pd.DataFrame:
    """Return the ramp starts in Référence_A1-A4 of one Overview file.

    Parameters
    ----------
    path : :class:`~pathlib.Path`
        Overview TDMS file.

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``feed``, ``t0`` (``wf_start_time``), ``s`` (ramp start [s since t0],
        extrapolated to the previous plateau), ``slope`` [A/s], ``from`` and
        ``to`` [A].
    """
    g = TdmsFile.read(path)["Courants_Alimentations"]
    rows = []
    for feed in ("A1", "A2", "A3", "A4"):
        ch = g[f"Référence_{feed}"]
        t0 = pd.Timestamp(ch.properties["wf_start_time"])
        y = np.asarray(ch[:], float)
        dy = np.diff(y)
        moving = np.abs(dy) > 3.0
        i = 1
        while i < len(dy) - 4:
            if moving[i] and not moving[max(i - 3, 0):i].any():
                k = i
                while k < len(dy) and moving[k] and np.sign(dy[k]) == np.sign(dy[i]):
                    k += 1
                seg = np.arange(i + 1, k + 1)  # samples on the ramp
                if seg.size >= 3:
                    a, b = np.polyfit(seg[1:], y[seg[1:]], 1) if seg.size >= 4 else np.polyfit(seg, y[seg], 1)
                    s = (y[i] - b) / a  # [s since t0], extrapolated to the plateau value
                    rows.append({"feed": feed, "t0": t0, "s": s, "slope": a, "from": y[i], "to": y[k]})
                i = k
            i += 1
    return pd.DataFrame(rows)


def match(day_file: str, pb_files: list[str]) -> pd.DataFrame:
    """Match one dmesg day to its Overview files and print the fit per file.

    Parameters
    ----------
    day_file : str
        ``dmesg<D>.dmesg`` file name (holds day D-1).
    pb_files : list of str
        Overview file names of that day.

    Returns
    -------
    :class:`~pandas.DataFrame`
        Matched pairs: feed, file, pigbrother time as stored and
        drift-corrected [s since 2023-01-01], kernel uptime [s], target [A].
    """
    cmds = parse(PUP / day_file)
    print(f"== {day_file}: {len(cmds)} commands, uptime {cmds.uptime.min():.0f} -> {cmds.uptime.max():.0f} s")
    r = pd.concat([ramp_starts(PB / f).assign(file=f) for f in pb_files], ignore_index=True)
    r["pb"] = (r.t0 - pd.Timestamp("2023-01-01")).dt.total_seconds() + r.s  # pb clock, as stored
    r["pb_corr"] = (r.t0 - pd.Timestamp("2023-01-01")).dt.total_seconds() + r.s * (1 - DRIFT / (1 + DRIFT))
    d = r.pb_corr.to_numpy()[:, None] - cmds.uptime.to_numpy()[None, :]
    h, e = np.histogram(d.ravel(), bins=np.arange(d.min(), d.max() + 1.0, 1.0))
    c0 = e[np.argmax(h)] + 0.5
    ii, kk = np.nonzero(np.abs(d - c0) < 3.0)
    m = pd.DataFrame({"feed": r.feed.to_numpy()[ii], "file": r.file.to_numpy()[ii], "pb": r.pb.to_numpy()[ii],
                      "pb_corr": r.pb_corr.to_numpy()[ii], "s": r.s.to_numpy()[ii],
                      "uptime": cmds.uptime.to_numpy()[kk], "target": cmds.target.to_numpy()[kk]})
    m = m.sort_values("uptime").drop_duplicates(["feed", "uptime"])
    print(f"   ramp starts {len(r)}, histogram peak {h.max()} at offset {c0:.1f} s; matched pairs {len(m)} "
          f"({m.uptime.nunique()} commands, feeds {sorted(m.feed.unique())})")
    for col, lab in (("pb", "pb clock as stored"), ("pb_corr", "pb clock drift-corrected (0.1732 %)")):
        for f, mf in m.groupby("file"):
            if mf.uptime.nunique() < 2:
                continue
            slope, c = np.polyfit(mf.uptime, mf[col], 1)
            res = mf[col] - (c + slope * mf.uptime)
            print(f"   {lab:38s} {f}: d(pb)/d(uptime) - 1 = {100 * (slope - 1):+.4f} % "
                  f"({3600 * (slope - 1):+.2f} s/h), rms {res.std():.3f} s, n {len(mf)}, span {np.ptp(mf.uptime) / 3600:.2f} h")
    return m


def main() -> None:
    """Run on 19 and 20 Sept 2023 and write dmesg2023_pairs.csv."""
    pd.set_option("display.width", 200)
    pairs = pd.concat([
        match("dmesg2023.09.20.dmesg", ["M9_Overview_230919-1701.tdms", "M9_Overview_230919-1906.tdms"]),
        match("dmesg2023.09.21.dmesg", ["M9_Overview_230920-1040.tdms", "M9_Overview_230920-1728.tdms"]),
    ])
    OUT.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OUT / "dmesg2023_pairs.csv", index=False)


if __name__ == "__main__":
    main()
