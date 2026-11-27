"""Zoom on one C9 insert spike: predicted vs measured voltage at 1 Hz, 120 Hz and 4.8 kHz."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from nptdms import TdmsFile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = Path.home() / "LNCMIG-Data/records"
WD = REPO / "examples/M9_M23072801_C9_insert_spikes"
TAG = "240804-091254"
OUT = REPO / "benchmarks/results/campaign/presentation"
TAP = "Interne7"
SIM, MEAS, ARC, CAP, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#52514e", "#e4e3df", "#fcfcfb"

run = next(iter(json.loads((WD / "provenance.json").read_text())["runs"].values()))
t0 = pd.Timestamp(run["window_utc"][0])
iv = pd.read_csv(REPO / "benchmarks/results/campaign/cooling/C9_240804-091254_event_intervals.csv")
files = {Path(f).name: f for f in run["spike"]}


def capture(name, channels=(TAP, "ALL_internes")):
    """(time on the run axis [s], {channel: values}) of one Spike capture."""
    with TdmsFile.open(ROOT / files[name]) as tf:
        g = tf["Tensions_Aimant"]
        ch = g[channels[0]]
        start = (pd.Timestamp(ch.properties["wf_start_time"]) - t0).total_seconds()
        dt = ch.properties["wf_increment"]
        data = {c: g[c][:] for c in channels}
    return start + dt * np.arange(len(data[channels[0]])), data


# 1. The capture with the largest spike on the tap (scan, or reuse the cached choice).
choice = OUT / "spike_zoom_choice.json"
if choice.exists():
    best = json.loads(choice.read_text())
else:
    best = {"score": -1.0}
    for k, name in enumerate(iv["file"]):
        t, d = capture(name, (TAP,))
        x = d[TAP]
        score = float(np.max(np.abs(x - np.median(x))))
        if score > best["score"]:
            best = {"file": name, "score": score, "t_peak": float(t[np.argmax(np.abs(x - np.median(x)))])}
        if k % 100 == 0:
            print(k, best, flush=True)
    choice.write_text(json.dumps(best))
print("chosen:", best)
tc, cap = capture(best["file"])
tp = best["t_peak"]

# 2. Archive (120 Hz): the tap and the insert total around the spike.
with TdmsFile.open(ROOT / run["archive"][0]) as tf:
    g = tf["Tensions_Aimant"]
    ch = g[TAP]
    a_start = (pd.Timestamp(ch.properties["wf_start_time"]) - t0).total_seconds()
    a_dt = ch.properties["wf_increment"]
    i0 = int((tp - 5 - a_start) / a_dt)
    i1 = int((tp + 5 - a_start) / a_dt)
    arc = {c: g[c][i0:i1] for c in (TAP, "ALL_internes")}
ta = a_start + a_dt * np.arange(i0, i0 + len(arc[TAP]))

# 3. Overview (1 Hz) measured and the LSODA prediction, insert total voltage.
z = np.load(REPO / "benchmarks/results/campaign_C9/runs/C9_240804-091254_LSODA_rtol1e-06.npz")
te = z["M23072801/exp_voltage_time"]
u_sim, u_meas = z["M23072801/exp_voltage_simulated"], z["M23072801/exp_voltage_measured"]

plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF})
fig, axes = plt.subplots(3, 1, figsize=(16, 13.5))


def style(ax):
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=13, loc="upper left", ncols=2)


# (a) insert total voltage, +/-3 s: prediction vs measurements at three rates.
ax = axes[0]
w = (te >= tp - 3) & (te <= tp + 3)
wa = (ta >= tp - 3) & (ta <= tp + 3)
ax.plot(tc - tp, cap["ALL_internes"], color=CAP, lw=0.8, label="measured, Spike capture 4.8 kHz")
ax.step(ta[wa] - tp, arc["ALL_internes"][wa], where="post", color=ARC, lw=1.6,
        label="measured, Archive 120 Hz (8.3 ms block means)")
ax.plot(te[w] - tp, u_meas[w], "o", color=MEAS, ms=9, label="measured, Overview 1 Hz")
ax.plot(te[w] - tp, u_sim[w], "-s", color=SIM, ms=8, lw=2, label="predicted (LSODA), 1 Hz")
ax.set_ylabel("insert voltage [V]")
ax.set_title("(a) Insert total voltage, ±3 s around the spike", fontsize=15, loc="left", color=INK2)
style(ax)

# (b) the tap over the 1 s capture.
ax = axes[1]
wa = (ta >= tc[0]) & (ta <= tc[-1])
ax.plot(tc - tp, cap[TAP], color=CAP, lw=0.8, label=f"{TAP}, Spike capture 4.8 kHz")
ax.step(ta[wa] - tp, arc[TAP][wa], where="post", color=ARC, lw=1.6, label=f"{TAP}, Archive 120 Hz")
ax.set_ylabel(f"{TAP} tap voltage [V]")
ax.set_title(f"(b) Tap {TAP} over the 1 s capture", fontsize=15, loc="left", color=INK2)
style(ax)

# (c) +/-25 ms around the peak: each Archive value is the mean of the 40 capture samples
# starting at its timestamp (decimation_check.py), drawn as a step over its 8.3 ms block.
ax = axes[2]
wc = np.abs(tc - tp) <= 0.025
wa = (ta >= tp - 0.025 - a_dt) & (ta <= tp + 0.025)
ax.plot(1e3 * (tc[wc] - tp), cap[TAP][wc], ".-", color=CAP, ms=5, lw=0.8, label="4.8 kHz samples")
ax.step(1e3 * (ta[wa] - tp), arc[TAP][wa], where="post", color=ARC, lw=2.4,
        label="Archive 120 Hz: mean of each 8.3 ms block")
ax.set_xlim(-25, 25)
ax.set_xlabel("time from the spike peak [ms]")
ax.set_ylabel(f"{TAP} tap voltage [V]")
ax.set_title("(c) ±25 ms around the peak: the block means average the dip and the peak",
             fontsize=15, loc="left", color=INK2)
style(ax)
for a in axes[:2]:
    a.set_xlabel("time from the spike peak [s]")

fig.tight_layout()
path = OUT / "spike_zoom.png"
fig.savefig(path, dpi=130)
peak = cap[TAP][np.argmin(np.abs(tc - tp))] - np.median(cap[TAP])
print(f"-> {path}; spike {peak:+.2f} V on {TAP} at t = {tp:.3f} s ({best['file']})")
print(f"insert U at the spike: predicted {np.interp(tp, te, u_sim):.2f} V, "
      f"measured 1 Hz {np.interp(tp, te, u_meas):.2f} V")
