"""pigbrother Overview clock vs Cirrus, all Cirrus days: offset and drift per Overview file.

Exploratory script kept for the records (2026-12-03); see the "Clocks" section of
prompts/event_root_cause_classification.md.

For each Cirrus setpoint command (raw mirror, absolute time from ``rawlog.py``) attributed to a housing
by its controller session (pupitre IP), find the matching ramp in that housing's Overview
``Référence_<feed>`` (1 Hz), extrapolate the ramp start, and fit per file:
offset = a + b * hours since ``wf_start_time`` (robust: residuals > 1 s dropped).

Result (328 files M8/M9/M10, 2025-03 → 2026-11): b = +6.23 s/h (0.173 %) everywhere; a ≈ 0 s
(2025-04 → 07), ≈ -0.5 s (2025-09 → 2026-06), sliding ≈ -1 s/day with resets from mid-2026.

Needs the raw Cirrus mirror and ``rawlog.py`` + ``out/sessions.csv`` from
magnetdb-duckdb-demo ``local_analysis/cirrus_raw_validation`` (git-ignored there), see common.py.
Writes cirrus_commands.csv, ramps.csv and fits.csv to benchmarks/results/clock_alignment/
(about 3.5 min with 16 workers).

Usage::

    python benchmarks/clock_alignment/survey.py
"""

import re
import sys
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import CIRRUS_MIRROR, CIRRUS_RAW_TOOLS, OUT, PIGBROTHER

warnings.filterwarnings("ignore")
RAW = CIRRUS_RAW_TOOLS
sys.path.insert(0, str(RAW))
import rawlog  # noqa: E402

MIRROR = CIRRUS_MIRROR
PB = PIGBROTHER
TZ = ZoneInfo("Europe/Paris")
IP_HOUSING = {"172.16.16.80": "M8", "172.16.16.90": "M9", "172.16.16.100": "M10"}
CMD = re.compile(r"nouvelle consigne de (-?[\d.]+) A")
MIN_STEP = 300.0  # [A]
MIN_PREV = 100.0  # [A] ramps from ~0 start late (converter start-up): skipped


def commands() -> pd.DataFrame:
    """Return all Cirrus setpoint commands of the raw mirror.

    Returns
    -------
    :class:`~pandas.DataFrame`
        ``feed``, ``epoch`` [s], ``utc`` and ``local`` (naive datetimes),
        ``target`` and ``prev`` [A], ``offset_source`` (``"anchor"`` or
        ``"mtime"``) and ``housing`` (from the controller session IP, None
        for local operation).
    """
    rows = []
    for feed in ("A1", "A2", "A3", "A4"):
        for seg in rawlog.segments(MIRROR / feed):
            for r in rawlog.segment_records(seg):
                m = CMD.search(r.message)
                if m:
                    rows.append({"feed": feed, "epoch": seg.offset + r.time, "target": float(m[1]),
                                 "offset_source": seg.offset_source})
    c = pd.DataFrame(rows).sort_values(["feed", "epoch"]).drop_duplicates(["feed", "epoch"])
    c["prev"] = c.groupby("feed").target.shift()
    c["utc"] = pd.to_datetime(c.epoch, unit="s")
    c["local"] = c.utc.dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    s = pd.read_csv(RAW / "out/sessions.csv", parse_dates=["start", "end"])
    s = s[s.ip.isin(IP_HOUSING)]
    c["housing"] = None
    for r in s.itertuples():
        m = (c.feed == r.feed) & (c.local >= r.start) & (c.local <= r.end)
        c.loc[m, "housing"] = IP_HOUSING[r.ip]
    return c


def overview_files() -> list[tuple[str, Path]]:
    """Overview files of M8, M9, M10 in the Cirrus period."""
    out = []
    for h in ("M8", "M9", "M10"):
        for f in sorted((PB / h / "Overview").glob(f"{h}_Overview_*.tdms")):
            m = re.search(r"_(\d{6})-(\d{4})", f.name)
            if m and "250318" <= m[1] <= "261106":
                out.append((h, f))
    return out


def one_file(job: tuple) -> tuple[list[dict], dict | None]:
    """Match Cirrus commands to the reference ramps of one Overview file.

    Parameters
    ----------
    job : tuple
        ``(housing, path, cmds)``: housing name, Overview file and the
        commands of that housing around the file period.

    Returns
    -------
    list of dict
        One row per matched ramp (offset [s] = pigbrother ramp start minus
        Cirrus command, hours since the file start).
    dict or None
        Per-file fit ``a_s`` [s], ``b_s_per_h`` [s/h], ``rms_s`` and counts;
        None when fewer than 3 ramps match.
    """
    housing, path, cmds = job
    from nptdms import TdmsFile

    try:
        g = TdmsFile.read(path)["Courants_Alimentations"]
    except Exception:  # noqa: BLE001
        return [], None
    rows = []
    t0 = None
    for feed in ("A1", "A2", "A3", "A4"):
        name = f"Référence_{feed}"
        if name not in [c.name for c in g.channels()]:
            continue
        ch = g[name]
        t0 = pd.Timestamp(ch.properties["wf_start_time"])
        dt = float(ch.properties["wf_increment"])
        y = np.asarray(ch[:], dtype=float)
        tt = (np.arange(len(y)) * dt)  # [s] since t0
        span = tt[-1] if len(tt) else 0
        cf = cmds[(cmds.feed == feed)]
        for r in cf.itertuples():
            tc = (r.utc - t0).total_seconds()  # command in "pb seconds" if no offset
            if not (-60 < tc < span + 400) or abs(r.target - r.prev) < MIN_STEP or abs(r.prev) < MIN_PREV:
                continue
            mid = 0.5 * (r.prev + r.target)
            sgn = np.sign(r.target - r.prev)
            w = np.flatnonzero((tt > tc - 60) & (tt < tc + 400))
            if w.size < 10:
                continue
            ys = y[w] * sgn
            cross = np.flatnonzero((ys[:-1] < mid * sgn) & (ys[1:] >= mid * sgn))
            if cross.size == 0:
                continue
            k = w[cross[np.argmin(np.abs(tt[w[cross]] - tc))]]
            lo, hi = r.prev + 0.1 * (r.target - r.prev), r.prev + 0.9 * (r.target - r.prev)
            a_, b_ = sorted((lo, hi))
            i0 = k
            while i0 > 0 and a_ <= y[i0 - 1] <= b_:
                i0 -= 1
            i1 = k + 1
            while i1 < len(y) - 1 and a_ <= y[i1 + 1] <= b_:
                i1 += 1
            seg = np.arange(i0, i1 + 1)
            seg = seg[(y[seg] >= a_) & (y[seg] <= b_)]
            if seg.size < 3:
                continue
            slope, icpt = np.polyfit(tt[seg], y[seg], 1)
            start = (r.prev - icpt) / slope
            rows.append({"housing": housing, "file": path.name, "feed": feed, "t0": t0, "cmd_utc": r.utc,
                         "elapsed_h": start / 3600, "offset_s": start - tc, "slope": slope, "n": seg.size,
                         "step": r.target - r.prev, "src": r.offset_source})
    if len(rows) < 3:
        return rows, None
    d = pd.DataFrame(rows)
    keep = np.ones(len(d), bool)
    for _ in range(3):  # robust line fit: drop residuals > 1 s
        if keep.sum() < 3:
            return rows, None
        if np.ptp(d.elapsed_h[keep]) < 0.2:
            a, b = np.median(d.offset_s[keep]), np.nan
            res = d.offset_s - a
        else:
            b, a = np.polyfit(d.elapsed_h[keep], d.offset_s[keep], 1)
            res = d.offset_s - (a + b * d.elapsed_h)
        keep = np.abs(res) < 1.0
    fit = {"housing": housing, "file": path.name, "t0": t0, "n": len(d), "n_kept": int(keep.sum()),
           "a_s": a, "b_s_per_h": b, "rms_s": float(np.std(res[keep])) if keep.sum() > 1 else np.nan,
           "span_h": float(np.ptp(d.elapsed_h[keep])), "feeds": ",".join(sorted(d.feed[keep].unique()))}
    return rows, fit


def main() -> None:
    """Run the survey and write cirrus_commands.csv, ramps.csv and fits.csv."""
    OUT.mkdir(parents=True, exist_ok=True)
    c = commands()
    c.to_csv(OUT / "cirrus_commands.csv", index=False)
    print(f"{len(c)} commands; by housing: {c.housing.value_counts(dropna=False).to_dict()}")
    c = c[c.housing.notna()]
    jobs = []
    for h, f in overview_files():
        m = re.search(r"_(\d{6})-(\d{4})", f.name)
        start = datetime.strptime(m[1] + m[2], "%y%m%d%H%M")
        ch = c[(c.housing == h) & (c.local > pd.Timestamp(start) - pd.Timedelta(hours=1)) &
               (c.local < pd.Timestamp(start) + pd.Timedelta(hours=30))]
        if len(ch) >= 3:
            jobs.append((h, f, ch))
    print(f"{len(jobs)} Overview files with >= 3 commands of their housing")
    ramps, fits = [], []
    with Pool(16) as p:
        for r, fit in p.imap_unordered(one_file, jobs, chunksize=2):
            ramps += r
            if fit:
                fits.append(fit)
    pd.DataFrame(ramps).to_csv(OUT / "ramps.csv", index=False)
    f = pd.DataFrame(fits).sort_values("t0")
    f.to_csv(OUT / "fits.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(f)} files fitted")
    good = f[(f.n_kept >= 5) & (f.span_h >= 0.5)]
    print(good.groupby("housing")[["a_s", "b_s_per_h", "rms_s", "n_kept"]].describe().round(3).T.to_string())


if __name__ == "__main__":
    main()
