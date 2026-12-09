"""Extract steady plateaus (both magnet pumps steady) with temperatures and load variables from pupitre files.

Exploratory script kept for the records (2026-12-04); see the "Temperature and load" section of
prompts/magnet_hydraulics_indicator_fix.md.

The pupitre files are those of the plateau table written by examples/magnet_hydraulics.py for one
magnet (run it first). A plateau is a run of >= 20 samples where both RpmH and RpmB stay within 10 rpm
over 60 s, above 900 rpm, with FlowH and FlowB > 1 l/s; each column is its median over the plateau.
Load history: EWMA (half-life 5-120 min) of the Bitter power UB*IB and of Ptot since the file start.
Flow-probe faults: ``magnet_scipy.flow_probe.check_flow_probe`` runs on each loop of each file;
``FlowH_repaired`` / ``FlowB_repaired`` is the fraction of the plateau's samples flagged as repaired
(dropout, stuck, probe). The flows stay as measured (a filled flow comes from the head, which would be
circular for flowmeter tests).
Files are loaded with python_magnetrun (``PYTHONPATH=~/github/python_magnetrun``).

Usage::

    python benchmarks/hydraulic_temperature/extract.py M9 M9Be           # ≈ 1.5 min
    python benchmarks/hydraulic_temperature/extract.py M10 M10Bitters
"""

import argparse
import logging
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import OUT, PLATEAUS, PUPITRE, REPO, plateaus_file

sys.path.insert(0, str(REPO))
from magnet_scipy.flow_probe import REPAIRED, check_flow_probe  # noqa: E402

COLS = ["RpmH", "RpmB", "FlowH", "FlowB", "HPH", "HPB", "BP", "TinH", "TinB", "teb", "debitbrut",
        "IH", "UH", "IB", "UB"]
EXTRA = ["Field", "Ptot", "Pmagnet", "tsb", "Tout", "TAlimout"]
TAUS = (5, 15, 30, 60, 120)  # [min] half-lives of the load history


def one_file(job: tuple) -> list[dict]:
    """Return the steady plateaus of one pupitre file.

    Parameters
    ----------
    job : tuple
        ``(housing, file name)``.

    Returns
    -------
    list of dict
        One row per plateau: file, length, medians of :data:`COLS`,
        :data:`EXTRA`, the load histories ``PB_ewm<tau>`` [MW] and
        ``Ptot_ewm<tau>``, ``t_run`` [min since file start], the
        peak-to-peak of ``IH`` and ``IB`` [A] over the plateau, and
        ``FlowH_repaired`` / ``FlowB_repaired`` (fraction of samples flagged
        as repaired by :func:`~magnet_scipy.flow_probe.check_flow_probe`).
    """
    housing, name = job
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    from python_magnetrun.MagnetRun import load_mrun

    try:
        df = load_mrun(str(PUPITRE / housing / name), housing=housing, auto_resolve=False).getMData().Data
    except Exception:  # noqa: BLE001 - unreadable file
        return []
    if any(c not in df.columns for c in COLS) or df.height < 90:
        return []
    a = {c: df[c].to_numpy().astype(float) if c in df.columns else np.full(df.height, np.nan) for c in COLS + EXTRA}
    t = df["t"].to_numpy().astype(float)
    index = pd.Timestamp("2000-01-01") + pd.to_timedelta(t, unit="s")
    pb = pd.Series(np.nan_to_num(a["UB"] * a["IB"]) / 1e6, index=index)  # [MW]
    pt = pd.Series(np.nan_to_num(a["Ptot"]), index=index)
    for tau in TAUS:
        a[f"PB_ewm{tau}"] = pb.ewm(halflife=pd.Timedelta(minutes=tau), times=index).mean().to_numpy()
        a[f"Ptot_ewm{tau}"] = pt.ewm(halflife=pd.Timedelta(minutes=tau), times=index).mean().to_numpy()
    a["t_run"] = t / 60
    repaired = {}
    for g in ("H", "B"):
        probe, _ = check_flow_probe(t, a[f"Flow{g}"], a[f"Rpm{g}"], a[f"HP{g}"], a["BP"])
        repaired[f"Flow{g}_repaired"] = np.isin(probe.flag.to_numpy(), REPAIRED)
    ok = (a["FlowH"] > 1) & (a["FlowB"] > 1)
    for r in ("RpmH", "RpmB"):
        s = pd.Series(a[r])
        ok &= ((s.rolling(60).max() - s.rolling(60).min()) <= 10).to_numpy() & (a[r] > 900)
    idx = np.flatnonzero(ok)
    rows = []
    for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []:
        if seg.size >= 20:
            row = {"file": name, "n": seg.size, **{c: float(np.nanmedian(v[seg])) for c, v in a.items()}}
            for c in ("IH", "IB"):
                row[f"{c}_ptp"] = float(np.ptp(a[c][seg]))
            for c, r in repaired.items():
                row[c] = float(r[seg].mean())
            rows.append(row)
    return rows


def main() -> None:
    """Command-line entry point: writes plateaus_<housing>.csv."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("housing", help="e.g. M9")
    ap.add_argument("magnet", help="magnet whose magnet_hydraulics plateau table lists the files, e.g. M9Be")
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args()
    e = pd.read_csv(PLATEAUS / args.magnet / f"{args.magnet}_plateaus.csv")
    with Pool(args.jobs) as p:
        rows = sum(p.map(one_file, [(args.housing, f) for f in sorted(e.file.unique())], chunksize=4), [])
    d = pd.DataFrame(rows).merge(e.drop_duplicates("file")[["file", "assembly", "partners"]], on="file")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(plateaus_file(args.housing), index=False)
    print(len(d), "plateaus with both pumps steady;", d[EXTRA].notna().mean().round(3).to_dict())
    print("plateaus with repaired flow samples:", {c: int((d[c] > 0).sum()) for c in ("FlowH_repaired", "FlowB_repaired")})


if __name__ == "__main__":
    main()
