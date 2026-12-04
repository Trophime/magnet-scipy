"""pigbrother Overview clock vs pupitre clock, any period (no Cirrus needed): offset and drift per Overview file.

Exploratory script kept for the records (2026-12-03); see the "Clocks" section of
prompts/event_root_cause_classification.md.

Current ramps are detected on both sides on the same converters: pupitre ``Idcct1-4`` (1 Hz, time labels
of the pupitre computer) and pigbrother Overview ``Courant_A1-A4`` (1 Hz, ``wf_start_time + i*dt``). Pairs
are found per converter by the most frequent difference once the known pigbrother drift (0.1732 %) is
removed, then per Overview file: offset = a + b * hours since ``wf_start_time``, with offset =
pigbrother ramp start (as stored) minus pupitre ramp start (both in local time).

Reference: on M9 2026-09-19 the pupitre labels are 0.49 s ahead of Cirrus (ramps.py), so
pigbrother - Cirrus ≈ a - 0.5 s at the file start.

Usage::

    python benchmarks/clock_alignment/pupitre_survey.py --start 2024-01-01 --end 2024-12-31
    python benchmarks/clock_alignment/pupitre_survey.py --start 2026-09-19 --end 2026-09-19 --housings M9
"""

import argparse
import re
import warnings
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUT, PIGBROTHER, PUPITRE, TZ

warnings.filterwarnings("ignore")
DRIFT = 6.235 / 3600  # pigbrother sample clock [fraction], from survey.py and dmesg2023.py
MIN_RATE = 15.0  # [A/s] a sample-to-sample change above this is "moving"
MIN_STEP = 300.0  # [A] smallest step used
MIN_FROM = 100.0  # [A] ramps from ~0 A start late after converter start-up: skipped
PAIRS = (("Idcct1", "Courant_A1"), ("Idcct2", "Courant_A2"), ("Idcct3", "Courant_A3"), ("Idcct4", "Courant_A4"))


def ramp_starts(t: np.ndarray, y: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Return the ramp starts of a 1 Hz current signal.

    Parameters
    ----------
    t : :class:`~numpy.ndarray`
        Time [s] (any origin), 1 s spacing.
    y : :class:`~numpy.ndarray`
        Current [A].

    Returns
    -------
    list of tuple
        ``(start [s], level before [A], level after [A], slope [A/s])`` per ramp:
        a run of at least 4 same-sign moves after at least 3 flat samples, start
        extrapolated from a line fit on the 10-90 % part to the level before.
    """
    dy = np.diff(y)
    moving = np.abs(dy) > MIN_RATE
    out = []
    i = 3
    while i < len(dy):
        if moving[i] and not moving[i - 3:i].any():
            k = i
            while k < len(dy) and moving[k] and np.sign(dy[k]) == np.sign(dy[i]):
                k += 1
            lo_level = float(np.median(y[i - 2:i + 1]))
            hi_level = float(y[min(k + 1, len(y) - 1)])
            step = hi_level - lo_level
            if k - i >= 4 and abs(step) >= MIN_STEP and abs(lo_level) >= MIN_FROM:
                seg = np.arange(i + 1, k + 1)
                a_, b_ = sorted((lo_level + 0.1 * step, lo_level + 0.9 * step))
                seg = seg[(y[seg] >= a_) & (y[seg] <= b_)]
                if seg.size >= 3:
                    a, b = np.polyfit(t[seg], y[seg], 1)
                    out.append(((lo_level - b) / a, lo_level, hi_level, a))
            i = k
        i += 1
    return out


def _local_seconds(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Seconds since 1970 of naive local datetimes (treated as UTC for arithmetic)."""
    return (pd.DatetimeIndex(ts) - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()


def pupitre_ramps(path) -> list[dict]:
    """Return the ramp starts of one pupitre file (local time, pupitre labels)."""
    try:
        p = pd.read_csv(path, sep="\t", skiprows=1, usecols=["Date", "Time"] + [a for a, _ in PAIRS])
    except Exception:  # noqa: BLE001 - unreadable or old format
        return []
    t = _local_seconds(pd.to_datetime(p.Date + " " + p.Time, format="%Y.%m.%d %H:%M:%S", errors="coerce"))
    rows = []
    for col, _ in PAIRS:
        y = p[col].to_numpy(dtype=float)
        ok = np.isfinite(t) & np.isfinite(y)
        for s, lo, hi, a in ramp_starts(t[ok], y[ok]):
            rows.append({"pupitre_file": path.name, "chan": col, "t": s, "from": lo, "to": hi, "slope": a})
    return rows


def overview_ramps(path) -> tuple[list[dict], float | None]:
    """Return the ramp starts of one Overview file (seconds since wf_start_time) and its start [local s]."""
    from nptdms import TdmsFile

    try:
        tdms = TdmsFile.read(path)
    except Exception:  # noqa: BLE001
        return [], None
    # group name changed over time ("Courants et Ref. Alimentations" before late 2021, "Courants_Alimentations" after)
    g = next((g for g in tdms.groups() if "Courant_A1" in [c.name for c in g.channels()]), None)
    if g is None:
        return [], None
    rows, t0 = [], None
    for col, chan in PAIRS:
        if chan not in [c.name for c in g.channels()]:
            continue
        ch = g[chan]
        start = pd.Timestamp(ch.properties["wf_start_time"]).tz_localize("UTC").tz_convert(TZ).tz_localize(None)
        t0 = _local_seconds([start])[0]
        y = np.asarray(ch[:], dtype=float)
        s_rel = np.arange(len(y)) * float(ch.properties["wf_increment"])
        for s, lo, hi, a in ramp_starts(s_rel, y):
            rows.append({"chan": col, "s": s, "from": lo, "to": hi, "slope": a})
    return rows, t0


def fit_file(job: tuple) -> tuple[list[dict], dict | None]:
    """Match the ramps of one Overview file to pupitre ramps and fit offset = a + b * elapsed.

    Parameters
    ----------
    job : tuple
        ``(housing, path, pupitre_ramps)``: housing, Overview file and the
        pupitre ramps of that housing (``chan``, ``t`` [local s], ``from``, ``to``).

    Returns
    -------
    list of dict
        Matched pairs.
    dict or None
        Per-file fit (``a_s`` [s], ``b_s_per_h`` [s/h], ``rms_s``, counts),
        None with fewer than 3 pairs.
    """
    housing, path, pr = job
    orows, t0 = overview_ramps(path)
    if not orows or t0 is None:
        return [], None
    o = pd.DataFrame(orows)
    o["pb"] = t0 + o.s
    o["pb_corr"] = t0 + o.s / (1 + DRIFT)
    pairs = []
    for col, _ in PAIRS:
        oc, pc = o[o.chan == col], pr[pr.chan == col]
        if oc.empty or pc.empty:
            continue
        d = oc.pb_corr.to_numpy()[:, None] - pc.t.to_numpy()[None, :]
        same = np.abs(oc.to.to_numpy()[:, None] - pc.to.to_numpy()[None, :]) < 0.02 * np.abs(pc.to.to_numpy())[None, :] + 30
        d = np.where(same & (np.abs(d) < 600), d, np.nan)
        for i, j in zip(*np.nonzero(np.isfinite(d))):
            pairs.append({"chan": col, "d": d[i, j], "pb": oc.pb.iloc[i], "s": oc.s.iloc[i], "pup": pc.t.iloc[j],
                          "pupitre_file": pc.pupitre_file.iloc[j], "to": pc.to.iloc[j]})
    if len(pairs) < 3:
        return [], None
    p = pd.DataFrame(pairs)
    h, e = np.histogram(p.d, bins=np.arange(-600, 601, 1.0))
    mode = e[np.argmax(h)] + 0.5
    p = p[(p.d - mode).abs() < 3].sort_values("d").drop_duplicates(["chan", "pup"]).drop_duplicates(["chan", "pb"])
    if len(p) < 3:
        return [], None
    p["offset_s"] = p.pb - p.pup
    p["elapsed_h"] = p.s / 3600
    keep = np.ones(len(p), bool)
    for _ in range(3):
        if keep.sum() < 3:
            return [], None
        if np.ptp(p.elapsed_h[keep]) < 0.2:
            a, b = float(np.median(p.offset_s[keep] - DRIFT * 3600 * p.elapsed_h[keep])), np.nan
            res = p.offset_s - (a + DRIFT * 3600 * p.elapsed_h)
        else:
            b, a = np.polyfit(p.elapsed_h[keep], p.offset_s[keep], 1)
            res = p.offset_s - (a + b * p.elapsed_h)
        keep = (res.abs() < 1.0).to_numpy()
    p = p.assign(housing=housing, file=path.name)
    fit = {"housing": housing, "file": path.name, "t0_local": pd.Timestamp(t0, unit="s"), "n": len(p),
           "n_kept": int(keep.sum()), "a_s": a, "b_s_per_h": b, "rms_s": float(res[keep].std()),
           "span_h": float(np.ptp(p.elapsed_h[keep])), "chans": ",".join(sorted(p.chan[keep].unique()))}
    return p[keep].to_dict("records"), fit


def main() -> None:
    """Command-line entry point: writes pupitre_fits_<tag>.csv and pupitre_pairs_<tag>.csv."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    ap.add_argument("--housings", nargs="+", default=["M8", "M9", "M10"])
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    d0, d1 = (datetime.strptime(x, "%Y-%m-%d") for x in (args.start, args.end))
    tag = f"{args.start}_{args.end}"

    pup_jobs, ov_jobs = [], []
    for h in args.housings:
        for f in sorted((PUPITRE / h).glob("*.txt")):
            try:
                day = datetime.strptime(f.name[:10], "%Y.%m.%d")
            except ValueError:
                continue
            if d0 - pd.Timedelta(days=1) <= day <= d1 + pd.Timedelta(days=1):
                pup_jobs.append((h, f))
        for f in sorted((PIGBROTHER / h / "Overview").glob(f"{h}_Overview_*.tdms")):
            m = re.search(r"_(\d{6})-\d{4}\.tdms$", f.name)
            if m and d0 <= datetime.strptime(m[1], "%y%m%d") <= d1:
                ov_jobs.append((h, f))
    print(f"{len(pup_jobs)} pupitre files, {len(ov_jobs)} Overview files")
    with Pool(args.jobs) as pool:
        pr = pool.map(pupitre_ramps, [f for _, f in pup_jobs], chunksize=4)
    pup = pd.DataFrame([dict(r, housing=h) for (h, _), rows in zip(pup_jobs, pr) for r in rows])
    print(f"{len(pup)} pupitre ramp starts")
    jobs = []
    for h, f in ov_jobs:
        start = datetime.strptime(re.search(r"_(\d{6}-\d{4})\.tdms$", f.name)[1], "%y%m%d-%H%M")
        t_start = _local_seconds([pd.Timestamp(start)])[0]
        ph = pup[(pup.housing == h) & (pup.t > t_start - 3600) & (pup.t < t_start + 40 * 3600)]
        if len(ph) >= 3:
            jobs.append((h, f, ph))
    pairs, fits = [], []
    with Pool(args.jobs) as pool:
        for p, fit in pool.imap_unordered(fit_file, jobs, chunksize=2):
            pairs += p
            if fit:
                fits.append(fit)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs).to_csv(OUT / f"pupitre_pairs_{tag}.csv", index=False)
    f = pd.DataFrame(fits).sort_values("t0_local") if fits else pd.DataFrame()
    f.to_csv(OUT / f"pupitre_fits_{tag}.csv", index=False)
    print(f"{len(f)} Overview files fitted")
    if len(f):
        pd.set_option("display.width", 220)
        good = f[(f.n_kept >= 5) & (f.span_h >= 0.5)]
        print(good[["housing", "file", "n_kept", "span_h", "a_s", "b_s_per_h", "rms_s", "chans"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
