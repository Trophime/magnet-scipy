"""Two charts for the presentation: insert vs Bitters error per case, flow bias per run over time."""

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from magnet_scipy.viewer import flow_check_table, load_hydraulics  # noqa: E402

OUT = REPO / "benchmarks/results/campaign/presentation"
OUT.mkdir(parents=True, exist_ok=True)
COLOR = {"M23072801": "#2a78d6", "M9Bitters_18MW": "#eb6834"}
LABEL = {"M23072801": "Insert M23072801", "M9Bitters_18MW": "Bitters M9 18 MW"}
INK, INK2, GRID, SURF = "#1b1b19", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF,
                     "axes.facecolor": SURF})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# 1. Voltage NRMSE per case, insert vs Bitters (LSODA rtol 1e-6; C7_230919 left out: trip).
acc = pd.concat([pd.read_csv(REPO / f"benchmarks/results/{d}/accuracy.csv")
                 for d in ("campaign", "campaign_C9")])
acc = acc[(acc.method == "LSODA") & (acc.rtol == 1e-6) & (acc.quantity == "voltage")]
acc = acc[acc.case != "C7_230919-190811"].drop_duplicates(["case", "circuit"])
cases = sorted(acc.case.unique())
fig, ax = plt.subplots(figsize=(16, 6.2))
x = np.arange(len(cases))
for k, (cid, color) in enumerate(COLOR.items()):
    d = acc[acc.circuit == cid].set_index("case").reindex(cases)
    ax.plot(x + (k - 0.5) * 0.18, 100 * d.nrmse_exp, "o", ms=10, color=color, mec=SURF, mew=2,
            label=f"{LABEL[cid]} (median {100 * d.nrmse_exp.median():.2f} %)")
ax.set_xticks(x, [c.replace("_", " ") for c in cases], fontsize=12, rotation=60, ha="right")
ax.set_ylabel("voltage RMSE / max |U| [%]")
ax.set_ylim(bottom=0)
style(ax)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "voltage_nrmse_per_case.png", dpi=150)
plt.close(fig)

# 2. Flow bias (model - measured) per run, over time: the insert's mid-2024 shift.
cfgs, seen = [], set()
for c in sorted(glob.glob(str(REPO / "examples/M9_M23072801_C*/circuit*.json"))):
    tag = c[-18:-5]
    if tag not in seen:
        seen.add(tag)
        cfgs.append(c)
t = flow_check_table(load_hydraulics(cfgs), 300.0)
t = t[t["mode"] == "ECO"].copy()
t["date"] = pd.to_datetime(t["run"].str[-13:-7], format="%y%m%d")
fig, ax = plt.subplots(figsize=(16, 6.2))
ax.axvspan(pd.Timestamp("2024-05-10"), pd.Timestamp("2024-07-15"), color=GRID, alpha=0.8, lw=0)
ax.text(pd.Timestamp("2024-06-12"), 2.9, "no runs\n10 May – 15 Jul 2024", ha="center", va="top",
        color=INK2, fontsize=13)
ax.axhline(0, color=INK2, lw=1)
for cid, color in COLOR.items():
    d = t[t.circuit == cid].sort_values("date")
    ax.plot(d["date"], d["flow_bias"], "o", ms=10, color=color, mec=SURF, mew=2, label=LABEL[cid])
ax.set_ylabel("flow bias, model − measured [l/s]")
style(ax)
ax.legend(frameon=False, loc="upper center")
fig.tight_layout()
fig.savefig(OUT / "flow_bias_over_time.png", dpi=150)
plt.close(fig)
print(sorted(p.name for p in OUT.glob("*.png")))
