"""Which rule turns the 4.8 kHz Spike capture into the 120 Hz Archive: pick or block mean?

For four C9 captures (the largest spike and three others), the Archive values of
``Interne7`` and ``ALL_internes`` inside the capture are compared with three rules
applied to the capture: keep one sample in 40, mean of the 40 samples ending at the
Archive timestamp, mean of the 40 samples starting at it, each at its best lag.
Result: mean of the block starting at the timestamp, to a few mV.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "LNCMIG-Data/records"
WD = REPO / "examples/M9_M23072801_C9_insert_spikes"
CH = ("Interne7", "ALL_internes")

run = next(iter(json.loads((WD / "provenance.json").read_text())["runs"].values()))
t0 = pd.Timestamp(run["window_utc"][0])
files = {Path(f).name: f for f in run["spike"]}
best = json.loads((REPO / "benchmarks/results/campaign/presentation/spike_zoom_choice.json").read_text())
intervals = pd.read_csv(REPO / "benchmarks/results/campaign/cooling/C9_240804-091254_event_intervals.csv")
names = [best["file"], *intervals["file"].iloc[[100, 400, 700]]]


def _start(ch) -> float:
    """Start of a TDMS channel on the run axis [s]."""
    return (pd.Timestamp(ch.properties["wf_start_time"]) - t0).total_seconds()


with TdmsFile.open(ROOT / run["archive"][0]) as tf:
    g = tf["Tensions_Aimant"]
    a_start, a_dt = _start(g[CH[0]]), g[CH[0]].properties["wf_increment"]
    archive = {c: g[c] for c in CH}
    print("archive dt", a_dt)
    for name in names:
        with TdmsFile.open(ROOT / files[name]) as tc:
            gc = tc["Tensions_Aimant"]
            c_start, c_dt = _start(gc[CH[0]]), gc[CH[0]].properties["wf_increment"]
            capture = {c: gc[c][:] for c in CH}
        n = len(capture[CH[0]])
        ratio = int(round(a_dt / c_dt))
        j0 = int(np.ceil((c_start - a_start) / a_dt)) + 2
        j1 = int((c_start + n * c_dt - a_start) / a_dt) - 2
        print(f"\n{name}: capture dt {c_dt:.3e} (ratio {a_dt / c_dt:.2f}), {n} samples, "
              f"{j1 - j0} archive samples inside")
        for c in CH:
            a, x = archive[c][j0:j1], capture[c]
            cs = np.concatenate([[0], np.cumsum(x)])
            res = {}
            for lag in range(-3 * ratio, 3 * ratio + 1):
                idx = np.round((a_start + a_dt * np.arange(j0, j1) - c_start) / c_dt).astype(int) + lag
                ok = (idx - ratio >= 0) & (idx + ratio < n)
                i = idx[ok]
                rules = {"pick": x[i],
                         "mean_before": (cs[i + 1] - cs[i + 1 - ratio]) / ratio,
                         "mean_after": (cs[i + ratio] - cs[i]) / ratio}
                for rule, v in rules.items():
                    rms = float(np.sqrt(np.mean((v - a[ok]) ** 2)))
                    if rule not in res or rms < res[rule][0]:
                        res[rule] = (rms, lag)
            print(f"  {c:13s} archive std in window {np.std(a):.3f} V; best rms diff:",
                  ", ".join(f"{rule} {rms:.4f} V (lag {lag})" for rule, (rms, lag) in res.items()))
