"""Per-tap spike test on C9: do the 936 insert spikes stand out in the 120 Hz Archive taps?

Model-free upper bound for a tap model: each Archive channel of ``Tensions_Aimant`` is
compared with its own 0.25 s rolling median (a smooth baseline, the best a model can
give at these time scales). The score of a 1 s window is the max deviation in it.
Spike capture windows are compared with 1 s windows at the same insert current, away
from any capture (AUC), and with a threshold set at 0.1 % false alarms per window.

Also reads every Spike capture (4.8 kHz) to find which tap carries the spike and its
peak, and checks the Archive rule: each 120 Hz value is the mean of the 40 capture
samples starting at its timestamp (``decimation_check.py``).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
from plot_campaign_cooling import matched_baseline  # noqa: E402

ROOT = Path.home() / "LNCMIG-Data/records"
WD = REPO / "examples/M9_M23072801_C9_insert_spikes"
OUT = REPO / "benchmarks/results/campaign/presentation"
CHANNELS = [f"Interne{k}" for k in range(1, 8)] + ["ALL_internes", "Externe1", "Externe2", "ALL_externes"]
MEDIAN_S = 0.25
FALSE_ALARM = 1e-3  # fraction of 1 s baseline windows above the threshold

run = next(iter(json.loads((WD / "provenance.json").read_text())["runs"].values()))
t0 = pd.Timestamp(run["window_utc"][0])


def _start(ch) -> float:
    """Start of a TDMS channel on the run axis [s]."""
    return (pd.Timestamp(ch.properties["wf_start_time"]) - t0).total_seconds()


# 1. Archive: every Tensions_Aimant channel and the insert current, deviation from a rolling median.
with TdmsFile.open(ROOT / run["archive"][0]) as tf:
    g = tf["Tensions_Aimant"]
    a_start, a_dt = _start(g[CHANNELS[0]]), g[CHANNELS[0]].properties["wf_increment"]
    arc = {c: g[c][:] for c in CHANNELS}
    current = np.abs(tf["Courants_Alimentations"]["Courant_GR1"][:])
n = min(len(current), *(len(v) for v in arc.values()))
t = a_start + a_dt * np.arange(n)
w = int(round(MEDIAN_S / a_dt)) | 1
dev = {c: np.abs(v[:n] - pd.Series(v[:n]).rolling(w, center=True, min_periods=1).median().to_numpy())
       for c, v in arc.items()}
noise = {c: 1.4826 * np.median(d) for c, d in dev.items()}

# 2. Spike captures: interval, spike tap and peak (4.8 kHz).
rows = []
for f in run["spike"]:
    with TdmsFile.open(ROOT / f) as tf:
        g = tf["Tensions_Aimant"]
        c_start, c_dt = _start(g[CHANNELS[0]]), g[CHANNELS[0]].properties["wf_increment"]
        x = {c: g[c][:] for c in CHANNELS}
    m = len(x[CHANNELS[0]])
    peaks = {c: np.max(np.abs(v - np.median(v))) for c, v in x.items()}
    tap = max(CHANNELS[:7], key=peaks.get)
    i = int(np.argmax(np.abs(x[tap] - np.median(x[tap]))))
    rows.append({"file": Path(f).name, "start": c_start, "end": c_start + m * c_dt,
                 "t_peak": c_start + i * c_dt, "spike_tap": tap,
                 **{f"cap_{c}": peaks[c] for c in CHANNELS}})
ev = pd.DataFrame(rows)
intervals = ev[["start", "end"]].to_numpy()


def scores(d: np.ndarray, iv: np.ndarray) -> np.ndarray:
    """Max of ``d`` within each interval (NaN if no sample)."""
    out = np.full(len(iv), np.nan)
    for j, (i0, i1) in enumerate(zip(np.searchsorted(t, iv[:, 0]), np.searchsorted(t, iv[:, 1]))):
        if i1 > i0:
            out[j] = d[i0:i1].max()
    return out


base = matched_baseline(t, current, intervals, np.random.default_rng(0), per_event=5)
summary = []
for c in CHANNELS:
    pos, neg = scores(dev[c], intervals), scores(dev[c], base)
    ev[f"arc_{c}"] = pos
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
    thr = float(np.quantile(neg, 1 - FALSE_ALARM))
    summary.append({"channel": c, "noise_V": noise[c], "auc": auc, "threshold_V": thr,
                    "detected_pct": 100 * float(np.mean(pos > thr)),
                    "spikes_on_this_tap": int((ev["spike_tap"] == c).sum()),
                    "cap_peak_median_V": float(ev[f"cap_{c}"].median())})
summary = pd.DataFrame(summary)

# Detection per spike tap: the spike seen on its own tap.
own = np.array([ev.loc[k, f"arc_{ev.loc[k, 'spike_tap']}"] for k in ev.index])
thr_own = summary.set_index("channel")["threshold_V"]
ev["detected_on_own_tap"] = own > ev["spike_tap"].map(thr_own).to_numpy()

OUT.mkdir(parents=True, exist_ok=True)
ev.to_csv(OUT / "tap_spike_test_events.csv", index=False)
summary.to_csv(OUT / "tap_spike_test.csv", index=False)
pd.set_option("display.width", 160)
print(summary.round(3).to_string(index=False))
print(f"\n{len(ev)} captures, {len(base)} baseline windows; spike taps: "
      f"{ev['spike_tap'].value_counts().to_dict()}")
print(f"detected on their own tap at {100 * FALSE_ALARM:g} % false alarms: "
      f"{int(ev['detected_on_own_tap'].sum())} / {len(ev)}")
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 100)):
    sel = np.array([lo <= ev.loc[k, f"cap_{ev.loc[k, 'spike_tap']}"] < hi for k in ev.index])
    if sel.any():
        print(f"  capture peak {lo}-{hi} V on the tap: {sel.sum():4d} spikes, "
              f"{ev['detected_on_own_tap'][sel].mean() * 100:5.1f} % detected")
