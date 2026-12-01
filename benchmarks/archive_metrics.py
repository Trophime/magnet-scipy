"""Bias / RMSE of the lumped model vs pigbrother Archive (120 Hz), C0 runs.

Two predictions per channel (7 insert taps, Bi, Be, circuit sums H, B):
  sim  : R(I_sim, Tin) I_sim + M dI_sim/dt  (closed-loop LSODA currents)
  meas : R(I_meas,Tin) I_meas + M dI_meas/dt (model evaluated on measured I)
Metrics on the 120 Hz grid and after 1 s block means (Overview-like).

Exploratory script kept for the records (2026-11-28); see
prompts/archive_deviation_detection.md. Outputs go to benchmarks/results/archive_metrics/.

Example
-------
::

    ../magnetdb-duckdb-demo/.venv/bin/python benchmarks/archive_metrics.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nptdms import TdmsFile
from scipy.signal import savgol_filter

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "benchmarks/results/archive_metrics"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "benchmarks"))
from tap_residuals import TAPS, ElementResistance, circuit_coupling, robust_sigma  # noqa: E402

DATA = REPO / "examples/M9_M23072801"
WD = REPO / "examples/M9_M23072801_C0_anchors"
RUNS = REPO / "benchmarks/results/campaign_newL/runs"
ROOT = Path("~/LNCMIG-Data/records").expanduser()
FS = 120.0

coupling = circuit_coupling(DATA / "M9_A230801_00_inductances_pairs.csv")
tables = {"H": pd.read_csv(DATA / "R_14Helices.csv"), "B": pd.read_csv(DATA / "R_M9Bitters_18MW.csv")}
resist = {tap: ElementResistance(tables[c], col) for tap, (_l, c, col) in TAPS.items()}


def read(tdms, group, name, t0):
    ch = next(c for c in tdms[group].channels() if c.name in (name, name.replace(" ", "_")))
    y = ch[:]
    start = np.datetime64(ch.properties["wf_start_time"], "us")
    tt = (start - t0) / np.timedelta64(1, "s") + float(ch.properties["wf_increment"]) * np.arange(len(y))
    return tt, y


def block(x, n=120):
    m = len(x) // n
    return np.nanmean(x[: m * n].reshape(m, n), axis=1)


def stats(r, mask):
    r = r[mask & np.isfinite(r)]
    return r.mean(), np.sqrt((r ** 2).mean())


prov = json.loads((WD / "provenance.json").read_text())
rows, lagrows, store = [], [], {}
for run in prov["runs"].values():
    tag = run["tag"]
    t0 = np.datetime64(pd.Timestamp(run["window_utc"][0]).to_datetime64(), "us")
    with TdmsFile.open(ROOT / run["archive"][0]) as tdms:
        t, i_h = read(tdms, "Courants_Alimentations", "Courant GR1", t0)
        _, i_b = read(tdms, "Courants_Alimentations", "Courant GR2", t0)
        taps = {k: read(tdms, "Tensions_Aimant", k, t0)[1] for k in TAPS}
    keep = (t >= 0) & (t <= run["time_end"])
    t, i_h, i_b = t[keep], i_h[keep], i_b[keep]
    taps = {k: v[keep] for k, v in taps.items()}
    I = {"H": i_h, "B": i_b}
    tin = {c: np.interp(t, *pd.read_csv(WD / f"{tag}_Tin_{g}.csv").iloc[:, :2].to_numpy().T)
           for c, g in (("H", "GR1"), ("B", "GR2"))}
    # dI/dt: raw central difference, and Savitzky-Golay (0.25 s, cubic)
    d_raw = {c: np.gradient(I[c], t) for c in I}
    d_sg = {c: savgol_filter(I[c], 31, 3, deriv=1, delta=1 / FS) for c in I}
    z = np.load(RUNS / f"C0_{tag}_LSODA_rtol1e-06.npz")
    I_sim = {c: np.interp(t, z["time"], z[f"{cid}/current"]) for c, cid in
             (("H", "M23072801"), ("B", "M9Bitters_18MW"))}
    d_sim = {c: np.interp(t, z["time"], np.gradient(z[f"{cid}/current"], z["time"])) for c, cid in
             (("H", "M23072801"), ("B", "M9Bitters_18MW"))}

    on = (np.abs(i_h) > 1000) & (np.abs(i_b) > 1000)
    ref = {c: np.interp(t, z["time"], z[f"{cid}/reference"]) for c, cid in
           (("H", "M23072801"), ("B", "M9Bitters_18MW"))}
    rate = np.maximum(np.abs(np.gradient(ref["H"], t)), np.abs(np.gradient(ref["B"], t)))
    ramp = pd.Series(rate > 5).rolling(int(10 * FS) + 1, center=True, min_periods=1).max().to_numpy().astype(bool)

    chans = {}
    for tap, (lab, c, _col) in TAPS.items():
        M = coupling.loc[lab]
        ur = lambda cur: resist[tap](cur, tin[c]) * cur  # noqa: E731
        chans[tap] = dict(c=c, meas=taps[tap],
                          sim=ur(I_sim[c]) + M["H"] * d_sim["H"] + M["B"] * d_sim["B"],
                          raw=ur(I[c]) + M["H"] * d_raw["H"] + M["B"] * d_raw["B"],
                          sg=ur(I[c]) + M["H"] * d_sg["H"] + M["B"] * d_sg["B"],
                          ur=ur(I[c]), ul=M["H"] * d_sg["H"] + M["B"] * d_sg["B"])
    for c in ("H", "B"):
        mem = [k for k, v in chans.items() if v["c"] == c]
        chans[c] = {k: sum(chans[m][k] for m in mem) for k in ("meas", "sim", "raw", "sg", "ur", "ul")} | {"c": c}

    store[tag] = dict(chans=chans, on=on, ramp=ramp)
    for name, ch in chans.items():
        row = dict(run=tag, channel=name)
        for pred in ("sim", "raw", "sg"):
            r = ch["meas"] - ch[pred]
            for reg, m in (("plateau", on & ~ramp), ("ramp", on & ramp)):
                b, e = stats(r, m)
                row[f"{pred}_{reg}_bias"], row[f"{pred}_{reg}_rmse"] = b, e
        # 1 Hz block means (Overview-like) of the SG prediction residual
        r1 = block(ch["meas"] - ch["sg"])
        on1, ramp1 = block(on.astype(float)) == 1, block(ramp.astype(float)) > 0
        for reg, m in (("plateau", on1 & ~ramp1), ("ramp", on1 & ramp1)):
            b, e = stats(r1, m)
            row[f"sg1Hz_{reg}_bias"], row[f"sg1Hz_{reg}_rmse"] = b, e
        # white noise of the residual (plateau): 120 Hz vs 1 Hz
        rr = ch["meas"] - ch["sg"]
        row["sigma120"] = robust_sigma(np.diff(rr[on & ~ramp])) / np.sqrt(2)
        row["sigma1"] = robust_sigma(np.diff(r1[on1 & ~ramp1])) / np.sqrt(2)
        rows.append(row)

    # U-vs-I channel lag: shift measured U by delta, minimise ramp RMSE of the SG residual
    for c in ("H", "B"):
        best = []
        for k in range(-60, 61):  # ±0.5 s
            u = np.roll(chans[c]["meas"], -k)
            r = (u - chans[c]["sg"])[on & ramp][70:-70]
            best.append((np.sqrt(np.mean(r ** 2)), k / FS))
        e, d = min(best)
        lagrows.append(dict(run=tag, circuit=c, lag_s=d, rmse_at_lag=e,
                            rmse_at_0=[x for x in best if x[1] == 0][0][0]))

# leave-one-out calibration r = a + b*U_R + g*U_L (120 Hz, SG), metrics of calibrated residual
cal = []
for tag, d in store.items():
    for name, ch in d["chans"].items():
        X, y = [], []
        for other, e in store.items():
            if other == tag:
                continue
            o = e["chans"][name]; m = e["on"] & np.isfinite(o["meas"])
            X.append(np.c_[np.ones(m.sum()), o["ur"][m], o["ul"][m]]); y.append((o["meas"] - o["sg"])[m])
        coef = np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0]
        r = ch["meas"] - ch["sg"] - (coef[0] + coef[1] * ch["ur"] + coef[2] * ch["ul"])
        row = dict(run=tag, channel=name, a_V=coef[0], b_R=coef[1], g_L=coef[2])
        for reg, m in (("plateau", d["on"] & ~d["ramp"]), ("ramp", d["on"] & d["ramp"])):
            row[f"{reg}_bias"], row[f"{reg}_rmse"] = stats(r, m)
            r1 = block(np.where(m, r, np.nan)); m1 = np.isfinite(r1)
            row[f"{reg}_rmse_1Hz"] = stats(r1, m1)[1]
            row[f"{reg}_sigma120"] = robust_sigma(np.diff(r[m])) / np.sqrt(2)
        cal.append(row)
cal = pd.DataFrame(cal)
cal.to_csv(OUT / "archive_metrics_calibrated.csv", index=False)

df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
out = OUT / "archive_metrics.csv"
df.to_csv(out, index=False)
cols = ["run", "channel"] + [f"{p}_{r}_{s}" for p in ("sim", "raw", "sg", "sg1Hz")
                             for r in ("plateau", "ramp") for s in ("bias", "rmse")]
print(df[cols].to_string(index=False))
print()
print(df[["run", "channel", "sigma120", "sigma1"]].to_string(index=False))
print()
print(pd.DataFrame(lagrows).to_string(index=False))
print()
print(cal.to_string(index=False))
