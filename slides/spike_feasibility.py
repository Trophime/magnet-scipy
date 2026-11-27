"""Are the C9 insert spikes visible in the 120 Hz Archive, the 1 Hz overview, or the model residual?

Score per window = max |x - rolling median| inside the window. Spike windows: +/-2 s around
each Spike capture time (file names, 1 s resolution). Baseline: random windows of the same
length away from spikes. Reports the ROC AUC of spike vs baseline scores.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from magnet_scipy.viewer import load_events  # noqa: E402

WD = REPO / "examples/M9_M23072801_C9_insert_spikes"
TAG = "240804-091254"
HALF = 2.0
run = next(iter(json.loads((WD / "provenance.json").read_text())["runs"].values()))
events = load_events(run)
spikes = np.array(sorted(e.t for e in events if e.kind.lower().startswith("spike")))
print(f"{len(spikes)} spike events, t = {spikes.min():.0f} .. {spikes.max():.0f} s")


def auc(pos, neg):
    """Probability that a spike window scores higher than a baseline window."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def scores(t, x, centres, med_window_s):
    dt = np.median(np.diff(t))
    w = max(3, int(round(med_window_s / dt)) | 1)
    dev = np.abs(x - pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy())
    out = []
    for c in centres:
        i0, i1 = np.searchsorted(t, [c - HALF, c + HALF])
        out.append(dev[i0:i1].max() if i1 > i0 else np.nan)
    return np.array(out)


rng = np.random.default_rng(0)
t_end = 14873.0
cand = rng.uniform(HALF, t_end - HALF, 20000)
far = np.min(np.abs(cand[:, None] - spikes[None, :]), axis=1) > 10.0
baseline = cand[far][:2000]

arch = pd.read_csv(WD / f"{TAG}_archive_U_GR1.csv")
over = pd.read_csv(WD / f"{TAG}_measured_U_GR1.csv")
z = np.load(REPO / "benchmarks/results/campaign_C9/runs/C9_240804-091254_LSODA_rtol1e-06.npz")
te, sim, meas = (z[f"M23072801/exp_voltage_{k}"] for k in ("time", "simulated", "measured"))

for label, t, x, med in (
    ("archive 120 Hz, U insert", arch["time"].to_numpy(), arch["voltage"].to_numpy(), 0.25),
    ("overview 1 Hz, U insert", over["time"].to_numpy(), over["voltage"].to_numpy(), 5.0),
    ("residual meas - LSODA, U insert", te, meas - sim, 5.0),
):
    sp, bl = scores(t, x, spikes, med), scores(t, x, baseline, med)
    sp, bl = sp[~np.isnan(sp)], bl[~np.isnan(bl)]
    print(f"{label:34s} spike median {np.median(sp):.4f}  baseline median {np.median(bl):.4f}  "
          f"AUC {auc(sp, bl):.3f}  (n={len(sp)}/{len(bl)})")
