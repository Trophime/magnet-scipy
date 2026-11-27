"""Residual excursions not explained by a Default/Spike capture, for every campaign run (LSODA rtol 1e-6)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(REPO))
import plot_campaign_cooling as pcc  # noqa: E402

from magnet_scipy.viewer import _provenance_run  # noqa: E402

WIN = 31  # rolling median window [samples, 1 Hz]
K = 8.0  # threshold in robust standard deviations
FLOOR = {"current": 20.0, "voltage": 2.0}  # [A], [V]
NEAR_EVENT = 10.0  # [s]
NEAR_CORNER = 5.0  # [s]
GAP = 5.0  # samples closer than this belong to one episode [s]
COOL = REPO / "benchmarks/results/campaign/cooling"

rows = []
for results in (REPO / "benchmarks/results/campaign", REPO / "benchmarks/results/campaign_C9"):
    for case, info in json.loads((results / "cases.json").read_text()).items():
        inp = pcc.case_inputs(case, info, results, "LSODA", 1e-6)
        if inp is None:
            continue
        prov = _provenance_run(inp["config"])
        cache = COOL / f"{case}_event_intervals.csv"
        ev = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["kind", "start", "end"])
        tr = inp["run"]["time"]
        for c in inp["run"]["circuits"]:
            ref = np.asarray(c.get("reference")) if c.get("reference") is not None else None
            # Corners of the reference: where its slope changes.
            corners = np.array([])
            if ref is not None:
                slope = np.gradient(ref, tr)
                corners = tr[np.flatnonzero(np.abs(np.diff(slope)) > 0.5 * np.nanmax(np.abs(slope)) * 0.05)]
            for q in ("current", "voltage"):
                t, sim, meas = pcc._exp(c, q)
                r = meas - sim
                med = pd.Series(r).rolling(WIN, center=True, min_periods=5).median().to_numpy()
                dev = r - med
                mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
                thr = max(K * mad, FLOOR[q])
                idx = np.flatnonzero(np.abs(dev) > thr)
                if not len(idx):
                    continue
                # Episodes: flagged samples closer than GAP seconds.
                breaks = np.flatnonzero(np.diff(t[idx]) > GAP)
                for seg in np.split(idx, breaks + 1):
                    t0, t1 = t[seg[0]], t[seg[-1]]
                    peak = seg[np.argmax(np.abs(dev[seg]))]
                    in_event = ev[(ev["end"] >= t0 - NEAR_EVENT) & (ev["start"] <= t1 + NEAR_EVENT)]
                    near_corner = len(corners) and np.min(np.abs(corners - t[peak])) <= NEAR_CORNER
                    cause = (f"capture: {','.join(sorted(set(in_event['kind'])))}" if len(in_event)
                             else "reference corner" if near_corner else "UNEXPLAINED")
                    rows.append({"case": case, "circuit": c["id"], "quantity": q, "t_start": round(t0, 1),
                                 "t_end": round(t1, 1), "n": len(seg), "peak_dev": round(float(dev[peak]), 2),
                                 "threshold": round(thr, 2), "current_A": round(float(np.interp(
                                     t[peak], *pcc._exp(c, "current")[::2])), 0), "cause": cause})

df = pd.DataFrame(rows)
out = REPO / "benchmarks/results/campaign/presentation/residual_excursions.csv"
df.to_csv(out, index=False)
print(df.groupby(["cause"]).size().to_string())
print()
print(df.groupby(["case", "cause"]).size().unstack(fill_value=0).to_string())
print()
u = df[df.cause == "UNEXPLAINED"].sort_values("peak_dev", key=np.abs, ascending=False)
print(u.head(40).to_string(index=False))
print(f"-> {out}")
