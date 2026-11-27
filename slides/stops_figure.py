"""The two mid-ramp fast stops of the Bitters-alone runs C1_231012 and C1_231013."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))
import plot_results as pr  # noqa: E402

OUT = REPO / "benchmarks/results/campaign/presentation"
SIM, MEAS, REF, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#52514e", "#52514e", "#e4e3df", "#fcfcfb"
CASES = (("C1_231012-163131", 991.0, "12 Oct 2023"), ("C1_231013-090926", 561.0, "13 Oct 2023"))
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF})

fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex="col")
for k, (case, t_stop, date) in enumerate(CASES):
    run, _ = pr.load_run(REPO / f"benchmarks/results/campaign/runs/{case}_LSODA_rtol1e-06.npz")
    c = run["circuits"][0]
    t = np.asarray(run["time"])
    ti, i_sim, i_meas = (np.asarray(a) for a in c["current_exp"])
    tu, u_sim, u_meas = (np.asarray(a) for a in c["voltage_exp"])
    w, wr, wu = ((x >= t_stop - 15) & (x <= t_stop + 15) for x in (ti, t, tu))

    # Free decay of the measured current: log-linear fit between 3 kA and 20 A after the drop.
    d = (ti > t_stop) & (i_meas < 3000) & (i_meas > 20)
    slope = np.polyfit(ti[d], np.log(i_meas[d]), 1)[0]
    tau = -1.0 / slope

    ax = axes[0, k]
    ax.plot(t[wr] - t_stop, np.asarray(c["reference"])[wr] / 1e3, color=REF, lw=1.5, ls="--",
            label="reference")
    ax.plot(ti[w] - t_stop, i_sim[w] / 1e3, "-s", color=SIM, ms=6, lw=2, label="predicted (LSODA)")
    ax.plot(ti[w] - t_stop, i_meas[w] / 1e3, "o", color=MEAS, ms=8, label="measured")
    res = np.max(np.abs(i_meas[w] - i_sim[w]))
    ax.set_title(f"{case} ({date}): free decay τ = {tau:.2f} s,\nresidual up to {res:.0f} A",
                 fontsize=15, loc="left", color=INK2)
    ax.set_ylabel("Bitters current [kA]")

    ax = axes[1, k]
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(tu[wu] - t_stop, u_sim[wu], "-s", color=SIM, ms=6, lw=2, label="predicted (LSODA)")
    ax.plot(tu[wu] - t_stop, u_meas[wu], "o", color=MEAS, ms=8, label="measured")
    ax.set_ylabel("Bitters voltage [V]")
    ax.set_xlabel("time from the start of the drop [s]")
    print(f"{case}: tau {tau:.2f} s, residual max {res:.0f} A, "
          f"U predicted min {u_sim[wu].min():.0f} V, U measured min {u_meas[wu].min():.1f} V")

for ax in axes.flat:
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=13, loc="upper right")
fig.tight_layout()
path = OUT / "fast_stops.png"
fig.savefig(path, dpi=130)
print(f"-> {path}")
